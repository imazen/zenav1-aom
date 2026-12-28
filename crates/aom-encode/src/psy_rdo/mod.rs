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
//!   CDEF strength selections and per-unit loop-restoration choices (`WIENER` /
//!   `SGRPROJ` vs damped `0.5×` Wiener vs `RESTORE_NONE`) using a
//!   [`zenpsy_api::PreparePatchSession`] metric with MSE-regularized hysteresis
//!   and signaling bit-cost accounting.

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
    EvalOpts, FrameView, MetricError, PreparePatchSession, PrepareReference, PreparedReference,
};

use color::{color_space_for, yuv_planes_to_rgb_buf};
use patch_filter::{refine_cdef_with_patch_session, refine_lr_with_patch_session};
use steering::{
    compute_b16_and_sb_mse, pool_map_to_grids, qindex_closest_to_ac_qstep, update_rdmult_factors,
    update_sb_qindexes,
};

use crate::key_frame::{
    EncodeConfig, KeyFrameConfig, KeyFrameError, KeyFramePlanes, KeyFramePsyOverride,
    encode_key_frame_with_psy_override,
};
use crate::pickcdef::CdefSearchResult;
use crate::rc::base_qindex_from_cq;

/// Internal trait abstracting over `Option<&M>` where `M` is either
/// [`NoMetric`] or a concrete [`PrepareReference`].
#[doc(hidden)]
pub trait PrimaryMetricSlot {
    type Prepared;
    fn prepare(
        &self,
        frame: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> Result<Option<Self::Prepared>, whereat::At<MetricError>>;
    fn evaluate_and_pool(
        &self,
        prepared: &mut Self::Prepared,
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
    ) -> Result<(f64, Vec<f64>, Vec<f64>), whereat::At<MetricError>>;
    fn is_present(&self) -> bool;
    fn primary_map_key(&self) -> Option<&str>;
}

impl PrimaryMetricSlot for NoMetric {
    type Prepared = ();
    fn is_present(&self) -> bool {
        false
    }
    fn prepare(
        &self,
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
    ) -> Result<Option<()>, whereat::At<MetricError>> {
        Ok(None)
    }
    fn evaluate_and_pool(
        &self,
        _: &mut (),
        _: &FrameView<'_>,
        _: EvalOpts<'_>,
        _: Option<&str>,
        _: Option<&str>,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), whereat::At<MetricError>> {
        unreachable!("NoMetric is never prepared")
    }
    fn primary_map_key(&self) -> Option<&str> {
        None
    }
}

impl<M: PrepareReference> PrimaryMetricSlot for M {
    type Prepared = PreparedReference<M::Prepared>;

    fn is_present(&self) -> bool {
        true
    }

    fn prepare(
        &self,
        frame: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> Result<Option<Self::Prepared>, whereat::At<MetricError>> {
        zenpsy_api::prepare_reference(self, frame, opts).map(Some)
    }

    fn evaluate_and_pool(
        &self,
        prepared: &mut Self::Prepared,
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
    ) -> Result<(f64, Vec<f64>, Vec<f64>), whereat::At<MetricError>> {
        let mut out_loss = 0.0f64;
        let mut b16 = vec![0.0f64; b16_cols * b16_rows];
        let mut sb = vec![0.0f64; sb_cols * sb_rows];
        prepared.with_evaluation(candidate, opts, &mut |eval| {
            let score = match score_key {
                Some(k) => eval.score(k).ok_or_else(|| {
                    whereat::at!(
                        MetricError::new(zenpsy_api::ErrorKind::Internal)
                            .with_message("requested score key missing")
                    )
                })?,
                None => eval.primary_score().ok_or_else(|| {
                    whereat::at!(
                        MetricError::new(zenpsy_api::ErrorKind::Internal)
                            .with_message("metric returned no primary score")
                    )
                })?,
            };
            out_loss = score.loss().ok_or_else(|| {
                whereat::at!(
                    MetricError::new(zenpsy_api::ErrorKind::UnsupportedInput)
                        .with_message("score lacks finite ordered perfect value")
                )
            })?;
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
        })?;
        Ok((out_loss, b16, sb))
    }

    fn primary_map_key(&self) -> Option<&str> {
        self.primary_map_key()
    }
}

/// Internal trait abstracting over `Option<&P>` where `P` is either
/// [`NoMetric`] or a concrete [`PreparePatchSession`].
#[doc(hidden)]
pub trait PatchMetricSlot {
    type Session<'s>
    where
        Self: 's;
    fn is_present(&self) -> bool;
    fn run_cdef_refine(
        &self,
        cfg: &KeyFrameConfig,
        opts: &EncodeConfig<'_>,
        psy_cfg: &PsyRdoConfig,
        src: &[&[u16]; 3],
        deblocked: &[&[u16]; 3],
        skip: &[bool],
        stride: usize,
        mi_rows: i32,
        mi_cols: i32,
        cdef_res: &mut CdefSearchResult,
        rdmult: i32,
    ) -> Result<usize, KeyFrameError>;
    fn run_lr_refine(
        &self,
        cfg: &KeyFrameConfig,
        opts: &EncodeConfig<'_>,
        psy_cfg: &PsyRdoConfig,
        src: &[&[u16]; 3],
        deblocked: &[&[u16]; 3],
        cur: &[&[u16]; 3],
        stride: usize,
        outcome: &mut LrSearchOutcome,
        rdmult: i32,
    ) -> Result<usize, KeyFrameError>;
}

impl PatchMetricSlot for NoMetric {
    type Session<'s> = ();
    fn is_present(&self) -> bool {
        false
    }
    fn run_cdef_refine(
        &self,
        _: &KeyFrameConfig,
        _: &EncodeConfig<'_>,
        _: &PsyRdoConfig,
        _: &[&[u16]; 3],
        _: &[&[u16]; 3],
        _: &[bool],
        _: usize,
        _: i32,
        _: i32,
        _: &mut CdefSearchResult,
        _: i32,
    ) -> Result<usize, KeyFrameError> {
        Ok(0)
    }
    fn run_lr_refine(
        &self,
        _: &KeyFrameConfig,
        _: &EncodeConfig<'_>,
        _: &PsyRdoConfig,
        _: &[&[u16]; 3],
        _: &[&[u16]; 3],
        _: &[&[u16]; 3],
        _: usize,
        _: &mut LrSearchOutcome,
        _: i32,
    ) -> Result<usize, KeyFrameError> {
        Ok(0)
    }
}

impl<P: PrepareReference> PatchMetricSlot for P
where
    P::Prepared: PreparePatchSession,
{
    type Session<'s>
        = ()
    where
        Self: 's;

    fn is_present(&self) -> bool {
        true
    }

    fn run_cdef_refine(
        &self,
        cfg: &KeyFrameConfig,
        opts: &EncodeConfig<'_>,
        psy_cfg: &PsyRdoConfig,
        src: &[&[u16]; 3],
        deblocked: &[&[u16]; 3],
        skip: &[bool],
        stride: usize,
        mi_rows: i32,
        mi_cols: i32,
        cdef_res: &mut CdefSearchResult,
        rdmult: i32,
    ) -> Result<usize, KeyFrameError> {
        refine_cdef_with_patch_session(
            self, cfg, opts, psy_cfg, src, deblocked, skip, stride, mi_rows, mi_cols, cdef_res,
            rdmult,
        )
    }

    fn run_lr_refine(
        &self,
        cfg: &KeyFrameConfig,
        opts: &EncodeConfig<'_>,
        psy_cfg: &PsyRdoConfig,
        src: &[&[u16]; 3],
        deblocked: &[&[u16]; 3],
        cur: &[&[u16]; 3],
        stride: usize,
        outcome: &mut LrSearchOutcome,
        rdmult: i32,
    ) -> Result<usize, KeyFrameError> {
        refine_lr_with_patch_session(
            self, cfg, opts, psy_cfg, src, deblocked, cur, stride, outcome, rdmult,
        )
    }
}

/// Encode a single AV1 key frame with perceptual RDO (Tier-2 closed-loop
/// spatial steering and/or Tier-3 `PatchSession` CDEF/LR post-filter
/// refinement).
///
/// The stock C-parity path [`crate::key_frame::encode_key_frame`] is never
/// altered; perceptual overrides are strictly local to this entry point.
pub fn encode_key_frame_with_psy<M: PrimaryMetricSlot, P: PatchMetricSlot>(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    req: PsyRdoRequest<'_, M, P>,
) -> Result<EncodedKeyFrameWithPsy, whereat::At<PsyRdoError>> {
    encode_key_frame_with_psy_inner(planes, cfg, opts, req).map_err(|e| whereat::at!(e))
}

fn encode_key_frame_with_psy_inner<M: PrimaryMetricSlot, P: PatchMetricSlot>(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    req: PsyRdoRequest<'_, M, P>,
) -> Result<EncodedKeyFrameWithPsy, PsyRdoError> {
    req.config.validate()?;
    cfg.validate_configuration()?;
    opts.check_stop()?;
    let w = cfg.width;
    let h = cfg.height;
    let base_q_nominal = base_qindex_from_cq(cfg.cq_level);

    // If lossless or no metric is attached, delegate cleanly to stock encode.
    let has_primary = req.primary.is_some_and(PrimaryMetricSlot::is_present);
    let has_patch = req.patch.is_some_and(PatchMetricSlot::is_present)
        && (req.config.patch_cdef_rdo || req.config.patch_lr_rdo);
    if base_q_nominal == 0 || (!has_primary && !has_patch) {
        let out = encode_key_frame_with_psy_override(planes, cfg, opts, false, None)?;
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

    let [src_stride_y, src_stride_u, _] =
        planes
            .strides()
            .unwrap_or([w, cfg.chroma_dims().0, cfg.chroma_dims().0]);

    // Build source image buffer in the configured metric format (used by Tier 2).
    let src_buf = if has_primary {
        Some(yuv_planes_to_rgb_buf(
            planes.y,
            planes.u,
            planes.v,
            src_stride_y,
            src_stride_u,
            w,
            h,
            cfg.ss_x,
            cfg.ss_y,
            cfg.monochrome,
            cfg.bit_depth,
            cfg.color,
            req.config.recon_format,
        ))
    } else {
        None
    };

    // Tier-3-only fast path (single encode with CDEF/LR patch refinement).
    if !has_primary {
        let patch_m = req.patch.expect("has_patch implies Some");
        let (unit, cdef_chg, lr_chg) = encode_once_with_hooks(
            planes,
            cfg,
            opts,
            req.config,
            None,
            None,
            None,
            Some(patch_m),
            false,
        )?;
        let bytes = unit.len();
        return Ok(EncodedKeyFrameWithPsy {
            unit,
            stats: PsyRdoStats {
                baseline_bytes: bytes,
                final_bytes: bytes,
                base_qindex_used: base_q_nominal,
                sb_qindex_min: base_q_nominal,
                sb_qindex_max: base_q_nominal,
                cdef_blocks_changed: cdef_chg,
                lr_units_changed: lr_chg,
                ..PsyRdoStats::default()
            },
        });
    }

    let primary = req.primary.expect("has_primary");
    let src_rgb = src_buf.as_ref().expect("src_buf");
    let color_space = color_space_for(cfg.color, req.config.recon_format);
    let src_view = src_rgb.as_frame_view(w as u32, h as u32, &color_space);
    let map_req = req
        .config
        .map_key
        .as_deref()
        .or_else(|| primary.primary_map_key());
    let base_opts = match map_req {
        Some(k) => EvalOpts::new().with_map(k),
        None => EvalOpts::new().with_native_map(),
    };
    let mut prepared = primary
        .prepare(&src_view, base_opts)?
        .expect("primary metric prepared");

    let mi_cols = ((w + 7) & !7) / 4;
    let mi_rows = ((h + 7) & !7) / 4;
    let b16_cols = mi_cols.div_ceil(4);
    let b16_rows = mi_rows.div_ceil(4);
    let sb_px = if cfg.sb_size_128 { 128 } else { 64 };
    let sb_cols = w.div_ceil(sb_px);
    let sb_rows = h.div_ceil(sb_px);

    // ---- Pass 0: stock baseline encode (with reference reconstruction) ----
    let base_enc = encode_key_frame_with_psy_override(planes, cfg, opts, true, None)?;
    let baseline_bytes = base_enc.unit.len();
    let (_, base_ref) = base_enc.reference.expect("keep_reference = true");

    let mut cand_rgb = yuv_planes_to_rgb_buf(
        &base_ref.y,
        &base_ref.u,
        &base_ref.v,
        base_ref.stride,
        base_ref.stride_uv,
        w,
        h,
        cfg.ss_x,
        cfg.ss_y,
        cfg.monochrome,
        cfg.bit_depth,
        cfg.color,
        req.config.recon_format,
    );
    let (mut cur_loss, mut cur_b16_d, mut cur_sb_d) = primary.evaluate_and_pool(
        &mut prepared,
        &cand_rgb.as_frame_view(w as u32, h as u32, &color_space),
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
        opts.check_stop()?;
        // Compute updated per-16x16 rdmult factors via Lagrangian marginal
        // sensitivity `sens = (d_norm / (m_norm + 0.05)) * lam_norm`.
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
            cdef_refiner: None,
            lr_refiner: None,
            cdef_blocks_changed: 0,
            lr_units_changed: 0,
        };
        let enc = encode_key_frame_with_psy_override(planes, cfg, opts, true, Some(&mut psy_ov))?;
        iterations_run += 1;
        let iter_bytes = enc.unit.len();
        let (_, iter_ref) = enc.reference.expect("keep_reference = true");

        cand_rgb = yuv_planes_to_rgb_buf(
            &iter_ref.y,
            &iter_ref.u,
            &iter_ref.v,
            iter_ref.stride,
            iter_ref.stride_uv,
            w,
            h,
            cfg.ss_x,
            cfg.ss_y,
            cfg.monochrome,
            cfg.bit_depth,
            cfg.color,
            req.config.recon_format,
        );
        let (iter_loss, next_b16_d, next_sb_d) = primary.evaluate_and_pool(
            &mut prepared,
            &cand_rgb.as_frame_view(w as u32, h as u32, &color_space),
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

        // Update closed-loop iso-bitrate feedback from observed byte ratio.
        let byte_ratio = (iter_bytes as f64) / (baseline_bytes.max(1) as f64);
        let log_br = byte_ratio.max(0.25).ln();
        if use_lambda {
            // Higher rdmult -> fewer bytes; positive log_br => raise rdmult bias.
            rate_lambda_bias = (rate_lambda_bias + 1.25 * log_br).clamp(-0.6, 0.8);
        }
        if use_sb_q || req.config.base_q_recenter {
            // Higher qstep -> fewer bytes; positive log_br => raise qstep bias.
            rate_qstep_bias = (rate_qstep_bias + 0.45 * log_br).clamp(-0.35, 0.45);
        }

        // Anti-Goodhart conservative RD acceptance guard:
        // On upward byte drift (`byte_ratio > 1.0`), enforce `beta >= 1.0 * rate_weight`
        // so byte inflation without steeper perceptual gain is rejected.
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
    if has_patch {
        let patch_m = req.patch.expect("has_patch");
        let rd_arg =
            best_has_rdmult.then_some((best_rdmult.as_slice(), b16_cols as i32, b16_rows as i32));
        let sb_arg = best_has_sb_q.then_some((best_sb_q.as_slice(), req.config.delta_q_res));
        let bq_arg = (best_base_q != base_q_nominal).then_some(best_base_q);
        let (t3_unit, cdef_chg, lr_chg) = encode_once_with_hooks(
            planes,
            cfg,
            opts,
            req.config,
            bq_arg,
            rd_arg,
            sb_arg,
            Some(patch_m),
            false,
        )?;
        cdef_blocks_changed = cdef_chg;
        lr_units_changed = lr_chg;
        if cdef_chg > 0 || lr_chg > 0 {
            best_bytes = t3_unit.len();
            best_unit = t3_unit;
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
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_once_with_hooks<P: PatchMetricSlot>(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    psy_cfg: &PsyRdoConfig,
    base_qindex: Option<i32>,
    rdmult_factors: Option<(&[f64], i32, i32)>,
    sb_qindex: Option<(&[i32], i32)>,
    patch_metric: Option<&P>,
    keep_reference: bool,
) -> Result<(Vec<u8>, usize, usize), KeyFrameError> {
    let mut cdef_fn = |src: &[&[u16]; 3],
                       deblocked: &[&[u16]; 3],
                       skip: &[bool],
                       stride: usize,
                       mi_rows: i32,
                       mi_cols: i32,
                       cdef_res: &mut CdefSearchResult,
                       rdmult: i32|
     -> Result<usize, KeyFrameError> {
        if let Some(pm) = patch_metric
            && psy_cfg.patch_cdef_rdo
        {
            pm.run_cdef_refine(
                cfg, opts, psy_cfg, src, deblocked, skip, stride, mi_rows, mi_cols, cdef_res,
                rdmult,
            )
        } else {
            Ok(0)
        }
    };
    let mut lr_fn = |src: &[&[u16]; 3],
                     deblocked: &[&[u16]; 3],
                     cur: &[&[u16]; 3],
                     stride: usize,
                     outcome: &mut LrSearchOutcome,
                     rdmult: i32|
     -> Result<usize, KeyFrameError> {
        if let Some(pm) = patch_metric
            && psy_cfg.patch_lr_rdo
        {
            pm.run_lr_refine(
                cfg, opts, psy_cfg, src, deblocked, cur, stride, outcome, rdmult,
            )
        } else {
            Ok(0)
        }
    };
    let use_cdef_hook = patch_metric.is_some() && psy_cfg.patch_cdef_rdo;
    let use_lr_hook = patch_metric.is_some() && psy_cfg.patch_lr_rdo;
    let mut ov = KeyFramePsyOverride {
        base_qindex,
        rdmult_factors_16x16: rdmult_factors,
        sb_qindex,
        cdef_refiner: use_cdef_hook.then_some(&mut cdef_fn),
        lr_refiner: use_lr_hook.then_some(&mut lr_fn),
        cdef_blocks_changed: 0,
        lr_units_changed: 0,
    };
    let enc = encode_key_frame_with_psy_override(planes, cfg, opts, keep_reference, Some(&mut ov))?;
    Ok((enc.unit, ov.cdef_blocks_changed, ov.lr_units_changed))
}
