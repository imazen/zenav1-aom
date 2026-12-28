//! Metric-agnostic perceptual rate-distortion optimization (RDO) for AV1
//! key-frame encoding via [`zenpsy_api`].
//!
//! Two composable tiers operate cleanly on top of the byte-exact AV1 encoder
//! without affecting default C-parity encodes when disabled:
//!
//! - **Tier 2 (closed-loop spatial steering):** measures exact per-16×16 and
//!   per-superblock luma MSE alongside a [`zenpsy_api::PrepareReference`]
//!   distortion map, computes first-order Lagrangian marginal sensitivity
//!   `sens = (d_norm / (mse_norm + 0.05)) * lam_norm` on active blocks, centers
//!   updates with bit-mass weights (`sqrt(mse_norm)`) plus closed-loop
//!   iso-bitrate feedback and `base_qindex` recentering, and folds the
//!   resulting per-16×16 `rdmult` multipliers into every partition node, mode,
//!   transform, and trellis decision (optionally paired with per-SB delta-q).
//! - **Tier 3 (post-filter `PatchSession` refinement):** refines per-64×64
//!   CDEF strength selections (including chroma UV and provisional `0 -> 1`
//!   table upgrades with active-block bit-cost guard) and per-unit
//!   loop-restoration choices (`WIENER` / `SGRPROJ` vs damped `0.5×` Wiener vs
//!   `RESTORE_NONE`) using a [`zenpsy_api::PreparePatchSession`] metric with
//!   normative AV1 filter reconstruction, transactional `try_patch`,
//!   `StagedPatchSession` multi-candidate staging, and MSE-regularized
//!   hysteresis.

mod color;
mod config;
mod patch_filter;
mod steering;

pub use config::{
    EncodedKeyFrameWithPsy, NoMetric, PsyRdoConfig, PsyRdoError, PsyRdoRequest, PsyRdoStats,
    PsyReconFormat,
};

use aom_dsp::quant::av1_ac_quant_qtx;
use aom_dsp::restore::pick::LrSearchOutcome;
use zenpsy_api::{
    EvalOpts, EvaluationRef, FrameView, MetricError, MetricResult, PatchSession,
    PreparePatchSession, PrepareReference, PreparedReference, WarmReference,
};

use color::{RgbMetricBuf, resolve_recon_format};
use patch_filter::PatchPostFilterRefiner;
use steering::{
    compute_b16_and_sb_mse, pool_map_to_grids, qindex_closest_to_ac_qstep, update_rdmult_factors,
    update_sb_qindexes,
};

use crate::key_frame::{
    EncodeConfig, KeyFrameConfig, KeyFrameError, KeyFramePlanes, KeyFramePsyOverride,
    encode_key_frame_with_psy_override, psy_validate_preflight,
};
use crate::pickcdef::CdefSearchResult;
use crate::rc::base_qindex_from_cq;

/// Internal post-filter refinement callback borrowed by `KeyFramePsyOverride`
/// across both CDEF and loop-restoration stages of one key-frame encode.
pub(crate) trait PostFilterRdoRefiner {
    #[allow(clippy::too_many_arguments)]
    fn refine_cdef(
        &mut self,
        src: &[&[u16]; 3],
        deblocked: &[&[u16]; 3],
        skip: &[bool],
        stride: usize,
        mi_rows: i32,
        mi_cols: i32,
        cdef_res: &mut CdefSearchResult,
        base_qindex: i32,
        rdmult: i32,
    ) -> Result<usize, KeyFrameError>;

    #[allow(clippy::too_many_arguments)]
    fn refine_lr(
        &mut self,
        src: &[&[u16]; 3],
        deblocked: &[&[u16]; 3],
        cur: &[&[u16]; 3],
        stride: usize,
        outcome: &mut LrSearchOutcome,
        base_qindex: i32,
        rdmult: i32,
    ) -> Result<usize, KeyFrameError>;
}

/// Convert a `zenpsy_api` error into `At<PsyRdoError>`, preserving the full
/// `whereat` trace without double-wrapping `At` and unifying cancellation
/// (`ErrorKind::Stopped`) onto `PsyRdoError::Encode(KeyFrameError::Cancelled)`.
fn metric_error(err: whereat::At<MetricError>) -> whereat::At<PsyRdoError> {
    if let Some(reason) = zenpsy_api::stop_reason(&err) {
        return err.map_error(|_| PsyRdoError::Encode(KeyFrameError::Cancelled(reason)));
    }
    err.map_error(PsyRdoError::Metric)
}

/// Select the RDO scalar score from an evaluation: explicit key if configured,
/// otherwise [`EvaluationRef::rdo_score`] (preferring non-`Max` `LinearEnergy`,
/// then non-`Max` scores, before `primary_score`).
pub(super) fn select_rdo_loss(
    eval: EvaluationRef<'_>,
    score_key: Option<&str>,
) -> MetricResult<f64> {
    let score = match score_key {
        Some(k) => eval.score(k).ok_or_else(|| {
            whereat::at!(
                MetricError::new(zenpsy_api::ErrorKind::UnsupportedRequest).with_message(format!(
                    "metric evaluation does not contain score key '{k}'"
                ))
            )
        })?,
        None => eval.rdo_score().ok_or_else(|| {
            whereat::at!(
                MetricError::new(zenpsy_api::ErrorKind::Internal)
                    .with_message("metric returned no usable scalar score")
            )
        })?,
    };
    score.loss().ok_or_else(|| {
        whereat::at!(
            MetricError::new(zenpsy_api::ErrorKind::UnsupportedInput)
                .with_message("score lacks finite ordered perfect value")
        )
    })
}

// ============================================================================
// Placeholder trait impls on `NoMetric` so `encode_key_frame_with_psy` needs
// no private/hidden wrapper traits on its public signature.
// ============================================================================

#[doc(hidden)]
pub struct NoEval(());

impl zenpsy_api::Evaluation for NoEval {
    fn scores(&self) -> impl Iterator<Item = zenpsy_api::Score<'_>> {
        core::iter::empty()
    }
}

impl zenpsy_api::Metric for NoMetric {
    type Output = NoEval;
    fn id(&self) -> zenpsy_api::MetricId {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
    fn evaluate(
        &mut self,
        _: &FrameView<'_>,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
}

impl WarmReference for NoMetric {
    type Output = NoEval;
    fn evaluate(&mut self, _: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<Self::Output> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
}

impl PrepareReference for NoMetric {
    type Prepared = NoMetric;
    fn warm_reference(&self, _: &FrameView<'_>, _: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
}

impl PatchSession for NoMetric {
    type Output = NoEval;
    fn with_current(
        &self,
        _: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
    fn reset_candidate(
        &mut self,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
    fn probe_patch(
        &mut self,
        _: zenpixels::PixelRect,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
    fn apply_patch(
        &mut self,
        _: zenpixels::PixelRect,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
}

impl PreparePatchSession for NoMetric {
    type Session<'a> = NoMetric;
    fn warm_patch_session<'a>(
        &'a self,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        unreachable!("NoMetric is a marker for an absent metric slot")
    }
}

// ============================================================================
// Internal evaluation & Tier-3 pass helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn eval_primary_and_pool<P: WarmReference>(
    prepared: &mut PreparedReference<P>,
    candidate: &FrameView<'_>,
    opts: EvalOpts<'_>,
    score_key: Option<&str>,
    map_key: Option<&str>,
    w: usize,
    h: usize,
    b16_cols: usize,
    b16_rows: usize,
    sb_px: usize,
    sb_cols: usize,
    sb_rows: usize,
) -> Result<(f64, Vec<f64>, Vec<f64>), whereat::At<PsyRdoError>> {
    let mut out_loss = 0.0f64;
    let mut b16 = vec![0.0f64; b16_cols * b16_rows];
    let mut sb = vec![0.0f64; sb_cols * sb_rows];
    prepared
        .with_evaluation(candidate, opts, &mut |eval| {
            out_loss = select_rdo_loss(*eval, score_key)?;
            let map = match map_key {
                Some(k) => eval.map(k),
                None => eval.primary_map(),
            }
            .ok_or_else(|| {
                whereat::at!(
                    MetricError::new(zenpsy_api::ErrorKind::NoMap)
                        .with_message("metric evaluation returned no spatial distortion map")
                )
            })?;
            pool_map_to_grids(
                &map, w, h, b16_cols, b16_rows, &mut b16, sb_px, sb_cols, sb_rows, &mut sb,
            )?;
            Ok(())
        })
        .map_err(metric_error)?;
    Ok((out_loss, b16, sb))
}

fn eval_scalar<P: WarmReference>(
    prepared: &mut PreparedReference<P>,
    candidate: &FrameView<'_>,
    opts: EvalOpts<'_>,
    score_key: Option<&str>,
) -> Result<f64, whereat::At<PsyRdoError>> {
    let mut out_loss = 0.0f64;
    prepared
        .with_evaluation(candidate, opts, &mut |eval| {
            out_loss = select_rdo_loss(*eval, score_key)?;
            Ok(())
        })
        .map_err(metric_error)?;
    Ok(out_loss)
}

struct Tier3PassResult {
    unit: Vec<u8>,
    reference: Option<crate::inter_frame::RefFrame>,
    cdef_blocks_changed: usize,
    lr_units_changed: usize,
    cdef_baseline_loss: Option<f64>,
    cdef_final_loss: Option<f64>,
    lr_baseline_loss: Option<f64>,
    lr_final_loss: Option<f64>,
    final_loss: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn run_tier3_pass<P: PreparePatchSession>(
    prepared: &PreparedReference<P>,
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    eval_pulse: &dyn how_far::Pulse,
    psy_cfg: &PsyRdoConfig,
    patch_fmt: PsyReconFormat,
    patch_score_key: Option<&str>,
    base_qindex: Option<i32>,
    rdmult_factors: Option<(&[f64], i32, i32)>,
    sb_qindex: Option<(&[i32], i32)>,
    keep_reference: bool,
) -> Result<Tier3PassResult, whereat::At<PsyRdoError>> {
    let mut refiner = PatchPostFilterRefiner::new(
        prepared,
        cfg,
        opts,
        eval_pulse,
        psy_cfg,
        patch_fmt,
        patch_score_key,
    );
    let encode_res = {
        let mut ov = KeyFramePsyOverride {
            base_qindex,
            rdmult_factors_16x16: rdmult_factors,
            sb_qindex,
            filter_refiner: Some(&mut refiner),
            cdef_blocks_changed: 0,
            lr_units_changed: 0,
        };
        encode_key_frame_with_psy_override(planes, cfg, opts, keep_reference, Some(&mut ov)).map(
            |enc| {
                (
                    enc.unit,
                    enc.reference.map(|(_, rf)| rf),
                    ov.cdef_blocks_changed,
                    ov.lr_units_changed,
                )
            },
        )
    };
    let stashed_err = refiner.metric_err.take();
    let cdef_baseline_loss = refiner.cdef_baseline_loss;
    let cdef_final_loss = refiner.cdef_final_loss;
    let lr_baseline_loss = refiner.lr_baseline_loss;
    let lr_final_loss = refiner.lr_final_loss;
    let final_loss = refiner.final_loss;
    match encode_res {
        Ok((unit, reference, cdef_blocks_changed, lr_units_changed)) => Ok(Tier3PassResult {
            unit,
            reference,
            cdef_blocks_changed,
            lr_units_changed,
            cdef_baseline_loss,
            cdef_final_loss,
            lr_baseline_loss,
            lr_final_loss,
            final_loss,
        }),
        Err(_) if stashed_err.is_some() => Err(metric_error(stashed_err.unwrap())),
        Err(e) => Err(whereat::at!(PsyRdoError::Encode(e))),
    }
}

fn extra_psy_memory_bytes(w: usize, h: usize, has_primary: bool, has_patch: bool) -> u64 {
    // Full-frame linear RGB f32 buffers (~24 B/px for src + cand/session base)
    // plus u16 reference/scratch planes (~12 B/px). Does not include the
    // caller-supplied metric's own internal working set.
    let px = (w as u64).saturating_mul(h as u64);
    if has_primary || has_patch {
        px.saturating_mul(36)
    } else {
        0
    }
}

/// Encode a single AV1 key frame with perceptual RDO (Tier-2 closed-loop
/// spatial steering and/or Tier-3 `PatchSession` CDEF/LR post-filter
/// refinement).
///
/// The stock C-parity path [`crate::key_frame::encode_key_frame`] is never
/// altered; perceptual overrides are strictly local to this entry point.
///
/// Resource-limit and allocation-budget checks include encoder planes and
/// perceptual RGB conversion scratch (~36 bytes/px), but do not include the
/// injected metric's own internal working set.
pub fn encode_key_frame_with_psy<M, P>(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    req: PsyRdoRequest<'_, M, P>,
) -> Result<EncodedKeyFrameWithPsy, whereat::At<PsyRdoError>>
where
    M: PrepareReference,
    P: PrepareReference,
    P::Prepared: PreparePatchSession,
{
    req.config.validate().map_err(|e| whereat::at!(e))?;
    let has_primary = req.primary.is_some();
    let has_patch_slot = req.patch.is_some();
    if has_patch_slot && !req.config.patch_cdef_rdo && !req.config.patch_lr_rdo {
        return Err(whereat::at!(PsyRdoError::InvalidConfig(
            "PsyRdoRequest::with_patch_metric requires at least one of patch_cdef_rdo or patch_lr_rdo",
        )));
    }
    let has_patch = has_patch_slot;

    let extra_mem = extra_psy_memory_bytes(cfg.width, cfg.height, has_primary, has_patch);
    if has_primary || has_patch {
        psy_validate_preflight(planes, cfg, opts, extra_mem)
            .map_err(|e| whereat::at!(PsyRdoError::Encode(e)))?;
    } else {
        cfg.validate_configuration()
            .map_err(|e| whereat::at!(PsyRdoError::Encode(e)))?;
    }
    opts.check_stop()
        .map_err(|e| whereat::at!(PsyRdoError::Encode(e)))?;

    let w = cfg.width;
    let h = cfg.height;
    let base_q_nominal = base_qindex_from_cq(cfg.cq_level);

    // If no metric is attached, delegate cleanly to stock encode.
    if !has_primary && !has_patch {
        let out = encode_key_frame_with_psy_override(planes, cfg, opts, false, None)
            .map_err(|e| whereat::at!(PsyRdoError::Encode(e)))?;
        let len = out.unit.len();
        return Ok(EncodedKeyFrameWithPsy {
            unit: out.unit,
            stats: PsyRdoStats {
                baseline_bytes: len,
                final_bytes: len,
                base_qindex_used: base_q_nominal,
                sb_qindex_min: base_q_nominal,
                sb_qindex_max: base_q_nominal,
                ..PsyRdoStats::default()
            },
        });
    }

    if base_q_nominal == 0 {
        return Err(whereat::at!(PsyRdoError::InvalidConfig(
            "perceptual RDO requires lossy encoding (cq_level > 0)",
        )));
    }

    match cfg.color.transfer_characteristics {
        1 | 2 | 4 | 5 | 6 | 8 | 13 | 14 | 15 | 16 => {}
        18 => {
            return Err(whereat::at!(PsyRdoError::InvalidConfig(
                "HLG (CICP transfer 18) is not supported on linear/sRGB perceptual RDO recon formats",
            )));
        }
        _ => {
            return Err(whereat::at!(PsyRdoError::InvalidConfig(
                "unsupported CICP transfer_characteristics for perceptual RDO",
            )));
        }
    }
    if !cfg.monochrome
        && !matches!(
            cfg.color.matrix_coefficients,
            0 | 1 | 2 | 5 | 6 | 7 | 9 | 10
        )
    {
        return Err(whereat::at!(PsyRdoError::InvalidConfig(
            "unsupported CICP matrix_coefficients for perceptual RDO",
        )));
    }

    let [src_stride_y, src_stride_u, src_stride_v] =
        planes
            .strides()
            .unwrap_or([w, cfg.chroma_dims().0, cfg.chroma_dims().0]);

    // Combine `opts.pulse` and `opts.stop` into a single borrowed `Pulse` so
    // cancellation reaches metric preparation, evaluation, and patch probes.
    let combined_pulse = match (opts.pulse, opts.stop) {
        (Some(p), Some(s)) => Some(how_far::WithStop::borrowed(p, s)),
        _ => None,
    };
    let stop_only_pulse = match (opts.pulse, opts.stop) {
        (None, Some(s)) => Some(how_far::StopOnly::borrowed(s)),
        _ => None,
    };
    let eval_pulse: &dyn how_far::Pulse = if let Some(cp) = combined_pulse.as_ref() {
        cp
    } else if let Some(p) = opts.pulse {
        p
    } else if let Some(sp) = stop_only_pulse.as_ref() {
        sp
    } else {
        &how_far::NoPulse
    };
    let score_opts = EvalOpts::new().with_pulse(eval_pulse);

    let patch_configured_fmt = req.config.patch_recon_format.unwrap_or(if has_primary {
        PsyReconFormat::Auto
    } else {
        req.config.recon_format
    });
    let patch_fmt = req.patch.map(|pm| {
        resolve_recon_format(
            patch_configured_fmt,
            pm.preferred_input_format(),
            cfg.bit_depth,
            cfg.color,
            cfg.monochrome,
        )
    });
    let primary_fmt = req.primary.map(|m| {
        resolve_recon_format(
            req.config.recon_format,
            m.preferred_input_format(),
            cfg.bit_depth,
            cfg.color,
            cfg.monochrome,
        )
    });
    if cfg.color.transfer_characteristics == 16
        && (patch_fmt == Some(PsyReconFormat::SrgbU8Packed)
            || primary_fmt == Some(PsyReconFormat::SrgbU8Packed))
    {
        return Err(whereat::at!(PsyRdoError::InvalidConfig(
            "PQ (CICP transfer 16) cannot be converted to SrgbU8Packed without tone mapping",
        )));
    }
    let patch_score_key = req.config.patch_score_key().or_else(|| {
        if !has_primary {
            req.config.score_key()
        } else {
            None
        }
    });

    // Build source image buffer lazily and reuse across primary/patch when their
    // resolved formats agree.
    let mut src_cache: Option<(PsyReconFormat, RgbMetricBuf)> = None;
    let fill_src_for = |cache: &mut Option<(PsyReconFormat, RgbMetricBuf)>, fmt: PsyReconFormat| {
        if cache.as_ref().is_none_or(|(f, _)| *f != fmt) {
            let mut buf = RgbMetricBuf::new(w, h, cfg.color, fmt);
            buf.fill_from_yuv_planes(
                planes.y,
                planes.u,
                planes.v,
                src_stride_y,
                src_stride_u,
                src_stride_v,
                w,
                h,
                cfg.ss_x,
                cfg.ss_y,
                cfg.monochrome,
                cfg.bit_depth,
                cfg.color,
            );
            *cache = Some((fmt, buf));
        }
    };

    // Prepare Tier-3 patch reference FIRST (once!) and fail fast on
    // `!supports_patch_session()` before preparing Tier-2 or running encodes.
    let mut prepared_patch = if let Some(pm) = req.patch {
        let pfmt = patch_fmt.expect("patch_fmt");
        fill_src_for(&mut src_cache, pfmt);
        let src_view = src_cache.as_ref().expect("src_cache").1.as_frame_view();
        let prep =
            zenpsy_api::prepare_reference(pm, &src_view, score_opts).map_err(metric_error)?;
        if !prep.supports_patch_session() {
            return Err(metric_error(whereat::at!(
                MetricError::new(zenpsy_api::ErrorKind::UnsupportedRequest).with_message(
                    "patch metric does not support PatchSession for its active configuration"
                )
            )));
        }
        Some(prep)
    } else {
        None
    };

    // Tier-3-only fast path (single encode with CDEF/LR patch refinement).
    if req.primary.is_none() {
        drop(src_cache);
        let prep_p = prepared_patch.as_mut().expect("prepared_patch");
        let pfmt = patch_fmt.expect("patch_fmt");
        let pass = run_tier3_pass(
            prep_p,
            planes,
            cfg,
            opts,
            eval_pulse,
            req.config,
            pfmt,
            patch_score_key,
            None,
            None,
            None,
            true,
        )?;
        let bytes = pass.unit.len();
        let final_loss = if let Some(fl) = pass.final_loss {
            Some(fl)
        } else if let Some(ref_frame) = pass.reference.as_ref() {
            let mut fb = RgbMetricBuf::new(w, h, cfg.color, pfmt);
            fb.fill_from_yuv_planes(
                &ref_frame.y,
                &ref_frame.u,
                &ref_frame.v,
                ref_frame.stride,
                ref_frame.stride_uv,
                ref_frame.stride_uv,
                w,
                h,
                cfg.ss_x,
                cfg.ss_y,
                cfg.monochrome,
                cfg.bit_depth,
                cfg.color,
            );
            Some(eval_scalar(
                prep_p,
                &fb.as_frame_view(),
                score_opts,
                patch_score_key,
            )?)
        } else {
            None
        };
        let baseline_loss = if pass.cdef_blocks_changed == 0 && pass.lr_units_changed == 0 {
            final_loss
        } else if let (Some(fl), Some(cb), Some(cf), Some(lb), Some(lf)) = (
            final_loss,
            pass.cdef_baseline_loss,
            pass.cdef_final_loss,
            pass.lr_baseline_loss,
            pass.lr_final_loss,
        ) {
            Some(fl + (cb - cf) + (lb - lf))
        } else if pass.lr_baseline_loss.is_some() {
            pass.lr_baseline_loss
        } else if let (Some(fl), Some(cb), Some(cf)) =
            (final_loss, pass.cdef_baseline_loss, pass.cdef_final_loss)
        {
            Some(fl + (cb - cf))
        } else {
            final_loss
        };
        return Ok(EncodedKeyFrameWithPsy {
            unit: pass.unit,
            stats: PsyRdoStats {
                baseline_loss,
                final_loss,
                baseline_bytes: bytes,
                final_bytes: bytes,
                base_qindex_used: base_q_nominal,
                sb_qindex_min: base_q_nominal,
                sb_qindex_max: base_q_nominal,
                cdef_blocks_changed: pass.cdef_blocks_changed,
                lr_units_changed: pass.lr_units_changed,
                cdef_baseline_loss: pass.cdef_baseline_loss,
                cdef_final_loss: pass.cdef_final_loss,
                lr_baseline_loss: pass.lr_baseline_loss,
                lr_final_loss: pass.lr_final_loss,
                ..PsyRdoStats::default()
            },
        });
    }

    let primary = req.primary.expect("primary checked Some");
    let p_fmt = primary_fmt.expect("primary_fmt");
    fill_src_for(&mut src_cache, p_fmt);
    let src_view = src_cache.as_ref().expect("src_cache").1.as_frame_view();
    let map_req = req
        .config
        .map_key
        .as_deref()
        .or_else(|| primary.primary_map_key());
    let base_opts = match map_req {
        Some(k) => score_opts.with_map(k),
        None => score_opts.with_native_map(),
    };
    let mut prepared =
        zenpsy_api::prepare_reference(primary, &src_view, base_opts).map_err(metric_error)?;
    drop(src_cache);

    let mi_cols = ((w + 7) & !7) / 4;
    let mi_rows = ((h + 7) & !7) / 4;
    let b16_cols = mi_cols.div_ceil(4);
    let b16_rows = mi_rows.div_ceil(4);
    let sb_px = if cfg.sb_size_128 { 128 } else { 64 };
    let sb_cols = w.div_ceil(sb_px);
    let sb_rows = h.div_ceil(sb_px);

    // Reusable full-frame RGB conversion buffer across all Tier-2 iterations.
    let mut cand_rgb = RgbMetricBuf::new(w, h, cfg.color, p_fmt);

    // ---- Pass 0: stock baseline encode (with reference reconstruction) ----
    let base_enc = encode_key_frame_with_psy_override(planes, cfg, opts, true, None)
        .map_err(|e| whereat::at!(PsyRdoError::Encode(e)))?;
    let baseline_bytes = base_enc.unit.len();
    let (_, base_ref) = base_enc.reference.expect("keep_reference = true");

    cand_rgb.fill_from_yuv_planes(
        &base_ref.y,
        &base_ref.u,
        &base_ref.v,
        base_ref.stride,
        base_ref.stride_uv,
        base_ref.stride_uv,
        w,
        h,
        cfg.ss_x,
        cfg.ss_y,
        cfg.monochrome,
        cfg.bit_depth,
        cfg.color,
    );
    let (mut cur_loss, mut cur_b16_d, mut cur_sb_d) = eval_primary_and_pool(
        &mut prepared,
        &cand_rgb.as_frame_view(),
        base_opts,
        req.config.score_key.as_deref(),
        map_req,
        w,
        h,
        b16_cols,
        b16_rows,
        sb_px,
        sb_cols,
        sb_rows,
    )?;
    let baseline_loss = cur_loss;

    let (mut cur_b16_mse, mut cur_sb_mse) = compute_b16_and_sb_mse(
        planes.y,
        src_stride_y,
        &base_ref.y,
        base_ref.stride,
        w,
        h,
        cfg.bit_depth,
        b16_cols,
        b16_rows,
        sb_px,
        sb_cols,
        sb_rows,
    );

    let mut cur_rdmult = vec![1.0f64; b16_cols * b16_rows];
    let mut cur_sb_q = vec![base_q_nominal; sb_cols * sb_rows];
    let mut cur_base_q = base_q_nominal;

    let mut best_unit = base_enc.unit;
    let mut best_loss = baseline_loss;
    let mut best_bytes = baseline_bytes;
    let mut best_rd_obj = 1.0f64;
    let mut best_rdmult = cur_rdmult.clone();
    let mut best_sb_q = cur_sb_q.clone();
    let mut best_base_q = base_q_nominal;
    let mut best_has_sb_q = false;
    let mut best_has_rdmult = false;

    let mut rate_lambda_bias = 0.0f64;
    let mut rate_qstep_bias = 0.0f64;
    let mut iterations_run = 0usize;
    let mut early_stopped = false;

    for iter in 0..req.config.iterations {
        opts.check_stop()
            .map_err(|e| whereat::at!(PsyRdoError::Encode(e)))?;
        let use_lambda = req.config.lambda_strength > 0.0;
        let use_sb_q = req.config.sb_q_strength > 0.0 && base_q_nominal > 0;
        if !use_lambda && !use_sb_q {
            break;
        }

        if use_lambda {
            let step = req.config.lambda_strength * if iter == 0 { 1.0 } else { 0.65 };
            update_rdmult_factors(
                &mut cur_rdmult,
                &cur_b16_d,
                &cur_b16_mse,
                step,
                req.config.max_rdmult_factor,
                rate_lambda_bias,
            );
        }
        if use_sb_q {
            let step = req.config.sb_q_strength * if iter == 0 { 1.0 } else { 0.65 };
            cur_base_q = update_sb_qindexes(
                &mut cur_sb_q,
                &cur_sb_d,
                &cur_sb_mse,
                base_q_nominal,
                cfg.bit_depth,
                step,
                req.config.max_sb_delta_q,
                req.config.delta_q_res,
                rate_qstep_bias,
                req.config.base_q_recenter,
            );
        } else if req.config.base_q_recenter && iter > 0 {
            let base_qstep = f64::from(av1_ac_quant_qtx(base_q_nominal, 0, cfg.bit_depth)).max(1.0);
            let target_qstep = base_qstep * rate_qstep_bias.exp();
            cur_base_q = qindex_closest_to_ac_qstep(target_qstep, cfg.bit_depth)
                .clamp((base_q_nominal - 8).max(1), (base_q_nominal + 8).min(255));
        }

        let rd_arg =
            use_lambda.then_some((cur_rdmult.as_slice(), b16_cols as i32, b16_rows as i32));
        let sb_arg = use_sb_q.then_some((cur_sb_q.as_slice(), req.config.delta_q_res));
        let bq_arg = (cur_base_q != base_q_nominal).then_some(cur_base_q);

        let mut psy_ov = KeyFramePsyOverride {
            base_qindex: bq_arg,
            rdmult_factors_16x16: rd_arg,
            sb_qindex: sb_arg,
            filter_refiner: None,
            cdef_blocks_changed: 0,
            lr_units_changed: 0,
        };
        let enc = encode_key_frame_with_psy_override(planes, cfg, opts, true, Some(&mut psy_ov))
            .map_err(|e| whereat::at!(PsyRdoError::Encode(e)))?;
        iterations_run += 1;
        let iter_bytes = enc.unit.len();
        let (_, iter_ref) = enc.reference.expect("keep_reference = true");

        cand_rgb.fill_from_yuv_planes(
            &iter_ref.y,
            &iter_ref.u,
            &iter_ref.v,
            iter_ref.stride,
            iter_ref.stride_uv,
            iter_ref.stride_uv,
            w,
            h,
            cfg.ss_x,
            cfg.ss_y,
            cfg.monochrome,
            cfg.bit_depth,
            cfg.color,
        );
        let (iter_loss, next_b16_d, next_sb_d) = eval_primary_and_pool(
            &mut prepared,
            &cand_rgb.as_frame_view(),
            base_opts,
            req.config.score_key.as_deref(),
            map_req,
            w,
            h,
            b16_cols,
            b16_rows,
            sb_px,
            sb_cols,
            sb_rows,
        )?;
        let (next_b16_mse, next_sb_mse) = compute_b16_and_sb_mse(
            planes.y,
            src_stride_y,
            &iter_ref.y,
            iter_ref.stride,
            w,
            h,
            cfg.bit_depth,
            b16_cols,
            b16_rows,
            sb_px,
            sb_cols,
            sb_rows,
        );

        let byte_ratio = (iter_bytes as f64) / (baseline_bytes.max(1) as f64);
        let log_br = byte_ratio.max(0.25).ln();
        if use_lambda {
            rate_lambda_bias = (rate_lambda_bias + 1.25 * log_br).clamp(-0.6, 0.8);
        }
        if use_sb_q || req.config.base_q_recenter {
            rate_qstep_bias = (rate_qstep_bias + 0.45 * log_br).clamp(-0.35, 0.45);
        }

        let rd_obj = if req.config.rate_weight <= 0.0 {
            if baseline_loss > 1e-12 {
                iter_loss / baseline_loss
            } else {
                iter_loss
            }
        } else if baseline_loss > 1e-12 {
            let beta = if byte_ratio > 1.0 {
                (1.10 * req.config.rate_weight).max(1.0)
            } else {
                0.85 * req.config.rate_weight
            };
            (iter_loss / baseline_loss) * byte_ratio.powf(beta)
        } else {
            iter_loss
        };

        if rd_obj < best_rd_obj - 1e-4 {
            best_rd_obj = rd_obj;
            best_loss = iter_loss;
            best_bytes = iter_bytes;
            best_unit = enc.unit;
            best_rdmult.clone_from(&cur_rdmult);
            best_sb_q.clone_from(&cur_sb_q);
            best_base_q = cur_base_q;
            best_has_rdmult = use_lambda;
            best_has_sb_q = use_sb_q;
        } else if iter >= 1 && byte_ratio.abs() > 0.0 && (log_br.abs() < 0.03) {
            early_stopped = true;
            cur_loss = iter_loss;
            break;
        }

        cur_loss = iter_loss;
        cur_b16_d = next_b16_d;
        cur_sb_d = next_sb_d;
        cur_b16_mse = next_b16_mse;
        cur_sb_mse = next_sb_mse;
    }
    let _ = cur_loss;

    // ---- Optional Tier-3 final polish pass on top of best Tier-2 plan ----
    let mut cdef_blocks_changed = 0usize;
    let mut lr_units_changed = 0usize;
    let mut cdef_baseline_loss = None;
    let mut cdef_final_loss = None;
    let mut lr_baseline_loss = None;
    let mut lr_final_loss = None;
    if let Some(prep_p) = prepared_patch.as_ref() {
        let pfmt = patch_fmt.expect("patch_fmt");
        let rd_arg =
            best_has_rdmult.then_some((best_rdmult.as_slice(), b16_cols as i32, b16_rows as i32));
        let sb_arg = best_has_sb_q.then_some((best_sb_q.as_slice(), req.config.delta_q_res));
        let bq_arg = (best_base_q != base_q_nominal).then_some(best_base_q);
        let pass = run_tier3_pass(
            prep_p,
            planes,
            cfg,
            opts,
            eval_pulse,
            req.config,
            pfmt,
            patch_score_key,
            bq_arg,
            rd_arg,
            sb_arg,
            true,
        )?;
        cdef_blocks_changed = pass.cdef_blocks_changed;
        lr_units_changed = pass.lr_units_changed;
        cdef_baseline_loss = pass.cdef_baseline_loss;
        cdef_final_loss = pass.cdef_final_loss;
        lr_baseline_loss = pass.lr_baseline_loss;
        lr_final_loss = pass.lr_final_loss;
        if cdef_blocks_changed > 0 || lr_units_changed > 0 {
            best_bytes = pass.unit.len();
            best_unit = pass.unit;
            if let Some(ref_frame) = pass.reference.as_ref() {
                cand_rgb.fill_from_yuv_planes(
                    &ref_frame.y,
                    &ref_frame.u,
                    &ref_frame.v,
                    ref_frame.stride,
                    ref_frame.stride_uv,
                    ref_frame.stride_uv,
                    w,
                    h,
                    cfg.ss_x,
                    cfg.ss_y,
                    cfg.monochrome,
                    cfg.bit_depth,
                    cfg.color,
                );
                best_loss = eval_scalar(
                    &mut prepared,
                    &cand_rgb.as_frame_view(),
                    score_opts,
                    req.config.score_key.as_deref(),
                )?;
            }
        }
    }

    let (sb_min, sb_max) = if best_has_sb_q && !best_sb_q.is_empty() {
        let mn = best_sb_q.iter().copied().min().unwrap_or(best_base_q);
        let mx = best_sb_q.iter().copied().max().unwrap_or(best_base_q);
        (mn, mx)
    } else {
        (best_base_q, best_base_q)
    };

    Ok(EncodedKeyFrameWithPsy {
        unit: best_unit,
        stats: PsyRdoStats {
            iterations_run,
            early_stopped,
            baseline_loss: Some(baseline_loss),
            final_loss: Some(best_loss),
            baseline_bytes,
            final_bytes: best_bytes,
            base_qindex_used: best_base_q,
            sb_qindex_min: sb_min,
            sb_qindex_max: sb_max,
            cdef_blocks_changed,
            lr_units_changed,
            cdef_baseline_loss,
            cdef_final_loss,
            lr_baseline_loss,
            lr_final_loss,
        },
    })
}
