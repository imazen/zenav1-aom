//! Tier-3 `PatchSession`-guided CDEF and loop-restoration refinement with
//! normative AV1 filter reconstruction, zero-allocation patch buffers,
//! `PreparedPatchSession::reset_candidate` reuse, `try_patch`, and
//! `StagedPatchSession` multi-candidate staging.

use aom_dsp::cdef::{CDEF_BSTRIDE, CDEF_VERY_LARGE, cdef_filter_block_16, cdef_find_dir};
use aom_dsp::entropy::lr::{
    LrFrameConfig, LrUnitInfo, RESTORE_NONE, RESTORE_WIENER, WIENER_FILT_TAP0_MAXV,
    WIENER_FILT_TAP0_MINV, WIENER_FILT_TAP1_MAXV, WIENER_FILT_TAP1_MINV, WIENER_FILT_TAP2_MAXV,
    WIENER_FILT_TAP2_MINV, WienerInfoLr,
};
use aom_dsp::restore::frame::{LrPlaneInput, loop_restoration_filter_frame_pulse};
use aom_dsp::restore::pick::LrSearchOutcome;
use zenpixels::PixelRect;
use zenpsy_api::{
    EvalOpts, MetricError, MetricResult, PatchDecision, PatchSession, PreparePatchSession,
    PreparedPatchSession, PreparedReference, StageDecision,
};

use super::color::RgbMetricBuf;
use super::config::{PsyRdoConfig, PsyReconFormat};
use super::{PostFilterRdoRefiner, select_rdo_loss};
use crate::key_frame::{EncodeConfig, KeyFrameConfig, KeyFrameError};
use crate::pickcdef::CdefSearchResult;

// AV1 normative CDEF & LR constants (libaom `cdef_block.h` / `restoration.h`).
const CDEF_VB: usize = 2;
const CDEF_HB: usize = 8;
const CDEF_SEC_STRENGTHS: i32 = 4;

const RESTORATION_UNIT_OFFSET: i32 = 8;
const RESTORATION_PROC_UNIT_SIZE: i32 = 64;
const RESTORATION_CTX_VERT: usize = 2;
const RESTORATION_BORDER: usize = 3;
const RESTORATION_EXTRA_HORZ: usize = 4;
const LR_MARGIN_H: usize = 20;
const LR_MARGIN_V: usize = 8;
const WIENER_FILTER_BITS: i32 = 7;
const WIENER_SUBPEL_TAPS: usize = 8;
const WIENER_MAX_CHUNK_W: usize = 64;

/// Stateful Tier-3 refiner sharing ONE `PreparedReference`, ONE
/// `PreparedPatchSession` (reused from CDEF into LR via `reset_candidate`),
/// and zero-allocation RGB buffers across both post-filter stages.
pub(super) struct PatchPostFilterRefiner<'a, P: PreparePatchSession> {
    prepared: &'a PreparedReference<P>,
    cfg: &'a KeyFrameConfig,
    opts: &'a EncodeConfig<'a>,
    eval_pulse: &'a dyn how_far::Pulse,
    psy_cfg: &'a PsyRdoConfig,
    patch_format: PsyReconFormat,
    patch_score_key: Option<&'a str>,
    session: Option<PreparedPatchSession<P::Session<'a>>>,
    base_buf: Option<RgbMetricBuf>,
    patch_buf: Option<RgbMetricBuf>,
    pub(super) cdef_baseline_loss: Option<f64>,
    pub(super) cdef_final_loss: Option<f64>,
    pub(super) lr_baseline_loss: Option<f64>,
    pub(super) lr_final_loss: Option<f64>,
    pub(super) final_loss: Option<f64>,
    pub(super) metric_err: Option<whereat::At<MetricError>>,
}

impl<'a, P: PreparePatchSession> PatchPostFilterRefiner<'a, P> {
    pub(super) fn new(
        prepared: &'a PreparedReference<P>,
        cfg: &'a KeyFrameConfig,
        opts: &'a EncodeConfig<'a>,
        eval_pulse: &'a dyn how_far::Pulse,
        psy_cfg: &'a PsyRdoConfig,
        patch_format: PsyReconFormat,
        patch_score_key: Option<&'a str>,
    ) -> Self {
        Self {
            prepared,
            cfg,
            opts,
            eval_pulse,
            psy_cfg,
            patch_format,
            patch_score_key,
            session: None,
            base_buf: None,
            patch_buf: None,
            cdef_baseline_loss: None,
            cdef_final_loss: None,
            lr_baseline_loss: None,
            lr_final_loss: None,
            final_loss: None,
            metric_err: None,
        }
    }

    fn stash_metric_err(&mut self, err: whereat::At<MetricError>) -> KeyFrameError {
        if let Some(reason) = zenpsy_api::stop_reason(&err) {
            return KeyFrameError::Cancelled(reason);
        }
        self.metric_err = Some(err);
        KeyFrameError::Unsupported("zenpsy metric evaluation failed during post-filter RDO")
    }

    /// Populate `self.base_buf` from `(y, u, v)` and either create `self.session`
    /// or reset it via `reset_candidate`, returning the baseline loss.
    #[allow(clippy::too_many_arguments)]
    fn reset_or_prepare_session(
        &mut self,
        y: &[u16],
        u: &[u16],
        v: &[u16],
        stride: usize,
        eval_opts: EvalOpts<'_>,
    ) -> Result<f64, KeyFrameError> {
        let w = self.cfg.width;
        let h = self.cfg.height;
        let base_buf = self
            .base_buf
            .get_or_insert_with(|| RgbMetricBuf::new(w, h, self.cfg.color, self.patch_format));
        base_buf.fill_from_yuv_planes(
            y,
            u,
            v,
            stride,
            stride,
            stride,
            w,
            h,
            self.cfg.ss_x,
            self.cfg.ss_y,
            self.cfg.monochrome,
            self.cfg.bit_depth,
            self.cfg.color,
        );
        let res = {
            let base_frame = base_buf.as_frame_view();
            if let Some(session) = self.session.as_mut() {
                session.reset_candidate(&base_frame, eval_opts).map(|_| ())
            } else {
                match self.prepared.prepare_patch_session(&base_frame, eval_opts) {
                    Ok(s) => {
                        self.session = Some(s);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
        };
        if let Err(e) = res {
            return Err(self.stash_metric_err(e));
        }
        let loss = match current_session_loss(
            self.session.as_ref().expect("session initialized"),
            self.patch_score_key,
        ) {
            Ok(v) => v,
            Err(e) => return Err(self.stash_metric_err(e)),
        };
        Ok(loss)
    }
}

impl<P: PreparePatchSession> PostFilterRdoRefiner for PatchPostFilterRefiner<'_, P> {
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
    ) -> Result<usize, KeyFrameError> {
        if !self.psy_cfg.patch_cdef_rdo {
            self.final_loss = None;
            return Ok(0);
        }
        let w = self.cfg.width;
        let h = self.cfg.height;
        let bd = self.cfg.bit_depth;
        let num_planes = self.cfg.num_planes();
        let ss_x = self.cfg.ss_x;
        let ss_y = self.cfg.ss_y;
        let nvfb = cdef_res.nvfb as usize;
        let nhfb = cdef_res.nhfb as usize;
        if nvfb == 0 || nhfb == 0 || cdef_res.unit_strength.len() != nvfb * nhfb {
            return Ok(0);
        }

        // Check if CDEF is active at all.
        let any_nonzero = (0..cdef_res.nb_cdef_strengths).any(|i| {
            cdef_res.cdef_strengths[i] != 0
                || (num_planes > 1 && cdef_res.cdef_uv_strengths[i] != 0)
        });
        if !any_nonzero {
            return Ok(0);
        }

        // If stock selected a single non-zero strength (`cdef_bits == 0`), build
        // a provisional 2-entry table with a gentler half-strength alternative
        // (falling back to (0, 0) if half == base) and only commit the `0 -> 1`
        // upgrade if whole-frame perceptual gain pays for the extra signaling bits.
        let was_single = cdef_res.nb_cdef_strengths <= 1;
        let orig_cdef = cdef_res.clone();
        if was_single {
            let base_y = cdef_res.cdef_strengths[0];
            let base_uv = if num_planes > 1 {
                cdef_res.cdef_uv_strengths[0]
            } else {
                0
            };
            let alt_y = half_cdef_strength(base_y);
            let alt_uv = half_cdef_strength(base_uv);
            let (cand_y, cand_uv) = if alt_y == base_y && alt_uv == base_uv {
                (0, 0)
            } else {
                (alt_y, alt_uv)
            };
            cdef_res.cdef_bits = 1;
            cdef_res.nb_cdef_strengths = 2;
            cdef_res.cdef_strengths[1] = cand_y;
            cdef_res.cdef_uv_strengths[1] = cand_uv;
            for v in &mut cdef_res.unit_strength {
                if *v >= 0 {
                    *v = 0;
                }
            }
        }

        let nb = cdef_res.nb_cdef_strengths;
        if nb < 2 {
            *cdef_res = orig_cdef;
            return Ok(0);
        }

        // Build exact baseline post-CDEF Y/U/V frame once (with cooperative cancellation).
        let mut cur_y = deblocked[0].to_vec();
        let mut cur_u = deblocked[1].to_vec();
        let mut cur_v = deblocked[2].to_vec();
        aom_dsp::cdef::frame::cdef_frame_pulse(
            &mut cur_y,
            stride,
            &mut cur_u,
            &mut cur_v,
            stride,
            &aom_dsp::cdef::frame::CdefFrameParams {
                mi_rows,
                mi_cols,
                num_planes,
                ss_x,
                ss_y,
                bit_depth: i32::from(bd),
                damping: cdef_res.cdef_damping,
                cdef_strengths: cdef_res.cdef_strengths,
                cdef_uv_strengths: cdef_res.cdef_uv_strengths,
                skip_txfm: skip,
                unit_strength: &cdef_res.unit_strength,
            },
            Some(self.eval_pulse),
        )
        .map_err(KeyFrameError::Cancelled)?;

        let eval_opts = EvalOpts::new().with_pulse(self.eval_pulse);
        let start_loss =
            self.reset_or_prepare_session(&cur_y, &cur_u, &cur_v, stride, eval_opts)?;
        self.cdef_baseline_loss = Some(start_loss);
        let mut cur_session_loss = start_loss;
        let supports_staged = self
            .session
            .as_mut()
            .expect("session active")
            .as_staged_mut()
            .is_some();

        let _ = self.patch_buf.get_or_insert_with(|| {
            RgbMetricBuf::new(w.min(64), h.min(64), self.cfg.color, self.patch_format)
        });

        let inv_peak2 = 1.0 / (f64::from((1u32 << bd) - 1)).powi(2);
        let rate_weight = self.psy_cfg.rate_weight;
        let tie_eps = if rate_weight > 0.0 { 0.0 } else { 1e-9 };
        let score_key = self.patch_score_key;
        let total_fbs = (nvfb * nhfb).max(1) as f64;
        let num_alts = nb - 1;
        let mut non_skip_fbs = 0usize;
        let mut changed_here = 0usize;

        let mut fb_prep = CdefFbScratch::new();
        let c_blk_stride = 64 >> ss_x;
        let c_blk_len = c_blk_stride * (64 >> ss_y);
        let mut cand_y_blk = vec![0u16; 64 * 64];
        let mut cand_u_blk = vec![0u16; c_blk_len];
        let mut cand_v_blk = vec![0u16; c_blk_len];
        let mut best_y_blk = vec![0u16; 64 * 64];
        let mut best_u_blk = vec![0u16; c_blk_len];
        let mut best_v_blk = vec![0u16; c_blk_len];

        for fbr in 0..nvfb {
            for fbc in 0..nhfb {
                self.opts.check_stop()?;
                let x0 = fbc * 64;
                let y0 = fbr * 64;
                if x0 >= w || y0 >= h {
                    continue;
                }
                let fb_idx = fbr * nhfb + fbc;
                let cur_raw = cdef_res.unit_strength[fb_idx];
                if cur_raw < 0 {
                    continue;
                }
                let cur_idx = cur_raw as usize;
                let bw = (w - x0).min(64);
                let bh = (h - y0).min(64);

                let cdef_count = fb_prep.prepare(
                    deblocked,
                    skip,
                    stride,
                    mi_rows,
                    mi_cols,
                    nvfb as i32,
                    nhfb as i32,
                    fbr as i32,
                    fbc as i32,
                    num_planes,
                    ss_x,
                    ss_y,
                    i32::from(bd),
                );
                if cdef_count == 0 {
                    continue;
                }
                non_skip_fbs += 1;

                let base_mse = block_mse_y(src[0], &cur_y, stride, x0, y0, bw, bh, inv_peak2);
                let rect = PixelRect::new(x0 as u32, y0 as u32, bw as u32, bh as u32);
                let cbw = (bw + ss_x) >> ss_x;
                let cbh = (bh + ss_y) >> ss_y;
                let cx0 = x0 >> ss_x;
                let cy0 = y0 >> ss_y;

                if num_alts == 1 {
                    let cand_idx = 1 - cur_idx;
                    fb_prep.filter_strength(
                        cdef_res.cdef_strengths[cand_idx],
                        if num_planes > 1 {
                            cdef_res.cdef_uv_strengths[cand_idx]
                        } else {
                            0
                        },
                        cdef_res.cdef_damping,
                        num_planes,
                        ss_x,
                        ss_y,
                        i32::from(bd),
                        &mut cand_y_blk,
                        &mut cand_u_blk,
                        &mut cand_v_blk,
                    );
                    let cand_mse = block_mse_patch_y(
                        src[0],
                        stride,
                        &cand_y_blk,
                        64,
                        x0,
                        y0,
                        bw,
                        bh,
                        inv_peak2,
                    );
                    let patch_buf = self.patch_buf.as_mut().expect("patch_buf");
                    patch_buf.fill_from_yuv_patch(
                        &cand_y_blk,
                        64,
                        &cand_u_blk,
                        &cand_v_blk,
                        c_blk_stride,
                        c_blk_stride,
                        true,
                        x0,
                        y0,
                        bw,
                        bh,
                        w,
                        h,
                        ss_x,
                        ss_y,
                        self.cfg.monochrome,
                        bd,
                        self.cfg.color,
                    );
                    let patch_frame = patch_buf.as_frame_view();
                    let mut accepted_loss = f64::INFINITY;
                    let try_res = self.session.as_mut().expect("session active").try_patch(
                        rect,
                        &patch_frame,
                        eval_opts,
                        &mut |eval| {
                            let cand_loss = select_rdo_loss(*eval, score_key)?;
                            if let Some(gain) = cdef_candidate_gain(
                                rate_weight,
                                total_fbs,
                                cur_session_loss,
                                cand_loss,
                                base_mse,
                                cand_mse,
                            ) && gain > tie_eps
                            {
                                accepted_loss = cand_loss;
                                Ok(PatchDecision::Commit)
                            } else {
                                Ok(PatchDecision::Rollback)
                            }
                        },
                    );
                    let decision = match try_res {
                        Ok(d) => d,
                        Err(e) => return Err(self.stash_metric_err(e)),
                    };
                    if decision == PatchDecision::Commit {
                        commit_cdef_planes(
                            &mut cur_y,
                            &mut cur_u,
                            &mut cur_v,
                            stride,
                            x0,
                            y0,
                            bw,
                            bh,
                            cx0,
                            cy0,
                            cbw,
                            cbh,
                            num_planes,
                            &cand_y_blk,
                            &cand_u_blk,
                            &cand_v_blk,
                            c_blk_stride,
                        );
                        cdef_res.unit_strength[fb_idx] = cand_idx as i32;
                        cur_session_loss = accepted_loss;
                        changed_here += 1;
                    }
                    continue;
                }

                // Multi-alternative (`nb >= 3`): use `StagedPatchSession` when
                // available, otherwise fall back to `with_probe_patch` + `with_apply_patch`.
                if supports_staged {
                    self.session
                        .as_mut()
                        .expect("session active")
                        .as_staged_mut()
                        .expect("staged checked")
                        .discard_staged();
                }

                let mut best_idx = cur_idx;
                let mut best_loss = cur_session_loss;
                let mut best_gain = 0.0f64;

                for cand_idx in 0..nb {
                    if cand_idx == cur_idx {
                        continue;
                    }
                    fb_prep.filter_strength(
                        cdef_res.cdef_strengths[cand_idx],
                        if num_planes > 1 {
                            cdef_res.cdef_uv_strengths[cand_idx]
                        } else {
                            0
                        },
                        cdef_res.cdef_damping,
                        num_planes,
                        ss_x,
                        ss_y,
                        i32::from(bd),
                        &mut cand_y_blk,
                        &mut cand_u_blk,
                        &mut cand_v_blk,
                    );
                    let cand_mse = block_mse_patch_y(
                        src[0],
                        stride,
                        &cand_y_blk,
                        64,
                        x0,
                        y0,
                        bw,
                        bh,
                        inv_peak2,
                    );
                    let patch_buf = self.patch_buf.as_mut().expect("patch_buf");
                    patch_buf.fill_from_yuv_patch(
                        &cand_y_blk,
                        64,
                        &cand_u_blk,
                        &cand_v_blk,
                        c_blk_stride,
                        c_blk_stride,
                        true,
                        x0,
                        y0,
                        bw,
                        bh,
                        w,
                        h,
                        ss_x,
                        ss_y,
                        self.cfg.monochrome,
                        bd,
                        self.cfg.color,
                    );
                    let patch_frame = patch_buf.as_frame_view();

                    let mut new_best = false;
                    if supports_staged {
                        let stage_res = self
                            .session
                            .as_mut()
                            .expect("session active")
                            .as_staged_mut()
                            .expect("staged checked")
                            .stage_patch(rect, &patch_frame, eval_opts, &mut |eval| {
                                let cand_loss = select_rdo_loss(*eval, score_key)?;
                                if let Some(gain) = cdef_candidate_gain(
                                    rate_weight,
                                    total_fbs,
                                    cur_session_loss,
                                    cand_loss,
                                    base_mse,
                                    cand_mse,
                                ) && gain > best_gain + tie_eps
                                {
                                    best_gain = gain;
                                    best_loss = cand_loss;
                                    best_idx = cand_idx;
                                    new_best = true;
                                    Ok(StageDecision::KeepAsBest)
                                } else {
                                    Ok(StageDecision::Discard)
                                }
                            });
                        if let Err(e) = stage_res {
                            return Err(self.stash_metric_err(e));
                        }
                    } else {
                        let mut cand_loss = f64::INFINITY;
                        let probe_res = self
                            .session
                            .as_mut()
                            .expect("session active")
                            .with_probe_patch(rect, &patch_frame, eval_opts, &mut |eval| {
                                cand_loss = select_rdo_loss(*eval, score_key)?;
                                Ok(())
                            });
                        if let Err(e) = probe_res {
                            return Err(self.stash_metric_err(e));
                        }
                        if let Some(gain) = cdef_candidate_gain(
                            rate_weight,
                            total_fbs,
                            cur_session_loss,
                            cand_loss,
                            base_mse,
                            cand_mse,
                        ) && gain > best_gain + tie_eps
                        {
                            best_gain = gain;
                            best_loss = cand_loss;
                            best_idx = cand_idx;
                            new_best = true;
                        }
                    }

                    if new_best {
                        best_y_blk.copy_from_slice(&cand_y_blk);
                        if num_planes > 1 {
                            best_u_blk.copy_from_slice(&cand_u_blk);
                            best_v_blk.copy_from_slice(&cand_v_blk);
                        }
                    }
                }

                if best_idx != cur_idx {
                    if supports_staged {
                        let commit_res = self
                            .session
                            .as_mut()
                            .expect("session active")
                            .as_staged_mut()
                            .expect("staged checked")
                            .commit_staged();
                        if let Err(e) = commit_res {
                            return Err(self.stash_metric_err(e));
                        }
                    } else {
                        let patch_buf = self.patch_buf.as_mut().expect("patch_buf");
                        patch_buf.fill_from_yuv_patch(
                            &best_y_blk,
                            64,
                            &best_u_blk,
                            &best_v_blk,
                            c_blk_stride,
                            c_blk_stride,
                            true,
                            x0,
                            y0,
                            bw,
                            bh,
                            w,
                            h,
                            ss_x,
                            ss_y,
                            self.cfg.monochrome,
                            bd,
                            self.cfg.color,
                        );
                        let patch_frame = patch_buf.as_frame_view();
                        let apply_res = self
                            .session
                            .as_mut()
                            .expect("session active")
                            .with_apply_patch(rect, &patch_frame, eval_opts, &mut |_| Ok(()));
                        if let Err(e) = apply_res {
                            return Err(self.stash_metric_err(e));
                        }
                    }
                    commit_cdef_planes(
                        &mut cur_y,
                        &mut cur_u,
                        &mut cur_v,
                        stride,
                        x0,
                        y0,
                        bw,
                        bh,
                        cx0,
                        cy0,
                        cbw,
                        cbh,
                        num_planes,
                        &best_y_blk,
                        &best_u_blk,
                        &best_v_blk,
                        c_blk_stride,
                    );
                    cdef_res.unit_strength[fb_idx] = best_idx as i32;
                    cur_session_loss = best_loss;
                    changed_here += 1;
                }
            }
        }

        if was_single {
            // Active-fraction & rdmult-aware `cdef_bits 0 -> 1` bit-cost guard:
            // adding 12 header bits + 1 bit per non-skip 64x64 FB must be paid
            // for by a genuine whole-frame perceptual loss reduction.
            let extra_bytes = (12.0 + non_skip_fbs as f64) / 8.0;
            let px = (w * h).max(1) as f64;
            let active_frac = (non_skip_fbs as f64 / total_fbs).clamp(0.10, 1.0);
            let q_factor = (1.0 - f64::from(base_qindex) / 280.0).max(0.08);
            // Higher rdmult corresponds to sparser bit budgets; tighten est_bpp accordingly.
            let rd_scale = (4000.0 / f64::from(rdmult.max(1))).sqrt().clamp(0.35, 1.25);
            let est_bpp = (0.45 * active_frac * q_factor * rd_scale).clamp(0.02, 0.50);
            let est_bytes = (px * est_bpp / 8.0).max(256.0);
            let rel_gain = if start_loss > 0.0 {
                (start_loss - cur_session_loss) / start_loss
            } else {
                0.0
            };
            let min_gain = if rate_weight > 0.0 {
                (2.0 * extra_bytes / est_bytes).max(0.012)
            } else {
                0.0
            };
            if changed_here == 0 || rel_gain <= min_gain {
                *cdef_res = orig_cdef;
                self.cdef_final_loss = Some(start_loss);
                self.final_loss = Some(start_loss);
                return Ok(0);
            }
        }

        self.cdef_final_loss = Some(cur_session_loss);
        self.final_loss = Some(cur_session_loss);
        Ok(changed_here)
    }

    fn refine_lr(
        &mut self,
        src: &[&[u16]; 3],
        deblocked: &[&[u16]; 3],
        cur: &[&[u16]; 3],
        stride: usize,
        outcome: &mut LrSearchOutcome,
        _base_qindex: i32,
        rdmult: i32,
    ) -> Result<usize, KeyFrameError> {
        let any_lr_active = outcome.frame_restoration_type[..self.cfg.num_planes()]
            .iter()
            .any(|&t| t != RESTORE_NONE);
        if !any_lr_active {
            return Ok(0);
        }
        let ftype_y = outcome.frame_restoration_type[0];
        if !self.psy_cfg.patch_lr_rdo || ftype_y == RESTORE_NONE || outcome.units[0].is_empty() {
            // Loop restoration still runs on at least one plane after CDEF, so
            // any CDEF-stage `final_loss` is stale relative to the delivered output.
            self.final_loss = None;
            return Ok(0);
        }
        let w = self.cfg.width;
        let h = self.cfg.height;
        let bd = self.cfg.bit_depth;
        let unit_size = outcome.unit_size;
        let lr_cfg = LrFrameConfig {
            frame_restoration_type: outcome.frame_restoration_type,
            unit_size: [unit_size; 3],
            crop_width: w as i32,
            crop_height: h as i32,
            superres_denom: 0,
        };
        let (nh_i, nv_i) = lr_cfg.plane_units(0, self.cfg.ss_x, self.cfg.ss_y);
        let (nh, nv) = (nh_i as usize, nv_i as usize);
        if nh == 0 || nv == 0 || outcome.units[0].len() != nh * nv {
            self.final_loss = None;
            return Ok(0);
        }

        // Apply stock loop restoration to produce exact baseline reconstruction
        // (with cooperative cancellation).
        let mut base_y = cur[0].to_vec();
        let mut base_u = cur[1].to_vec();
        let mut base_v = cur[2].to_vec();
        let optimized_lr = !self.cfg.enable_cdef;
        {
            let mut inputs = vec![
                LrPlaneInput {
                    cur: &mut base_y,
                    deblocked: deblocked[0],
                    stride,
                    units: &outcome.units[0],
                },
                LrPlaneInput {
                    cur: &mut base_u,
                    deblocked: deblocked[1],
                    stride,
                    units: &outcome.units[1],
                },
                LrPlaneInput {
                    cur: &mut base_v,
                    deblocked: deblocked[2],
                    stride,
                    units: &outcome.units[2],
                },
            ];
            inputs.truncate(self.cfg.num_planes());
            loop_restoration_filter_frame_pulse(
                &mut inputs,
                &lr_cfg,
                self.cfg.ss_x,
                self.cfg.ss_y,
                i32::from(bd),
                optimized_lr,
                Some(self.eval_pulse),
            )
            .map_err(KeyFrameError::Cancelled)?;
        }

        // Reuse `self.base_buf` and `self.session` via `reset_candidate`!
        let eval_opts = EvalOpts::new().with_pulse(self.eval_pulse);
        let mut cur_session_loss =
            self.reset_or_prepare_session(&base_y, &base_u, &base_v, stride, eval_opts)?;
        self.lr_baseline_loss = Some(cur_session_loss);
        let supports_staged = self
            .session
            .as_mut()
            .expect("session active")
            .as_staged_mut()
            .is_some();

        let _ = self.patch_buf.get_or_insert_with(|| {
            RgbMetricBuf::new(
                w.min(unit_size as usize),
                h.min(unit_size as usize),
                self.cfg.color,
                self.patch_format,
            )
        });

        let mut lr_filter = LrPlaneUnitFilter::new(
            cur[0],
            deblocked[0],
            stride,
            w,
            h,
            i32::from(bd),
            optimized_lr,
        );
        let unit_rects = lr_plane0_unit_rects(w as i32, h as i32, unit_size, nh_i);
        let total_units = unit_rects.len().max(1) as f64;
        let inv_peak2 = 1.0 / (f64::from((1u32 << bd) - 1)).powi(2);
        let rate_weight = self.psy_cfg.rate_weight;
        let tie_eps = if rate_weight > 0.0 { 0.0 } else { 1e-9 };
        let score_key = self.patch_score_key;
        // Mild rdmult-aware MSE weight floor (`0.15` nominal calibrated on aom_ab2).
        let lr_mse_weight = 0.15
            * (f64::from(rdmult.max(1)) / 4000.0)
                .powf(0.08)
                .clamp(0.85, 1.20);

        let mut none_y = Vec::new();
        let mut damped_y = Vec::new();
        let mut changed = 0usize;

        for (uidx, v_start, v_end, h_start, h_end) in unit_rects {
            self.opts.check_stop()?;
            let cur_unit = outcome.units[0][uidx];
            if cur_unit.restoration_type == RESTORE_NONE {
                continue;
            }
            let x0 = h_start as usize;
            let y0 = v_start as usize;
            let uw = (h_end - h_start) as usize;
            let uh = (v_end - v_start) as usize;
            if uw == 0 || uh == 0 {
                continue;
            }

            let base_mse = block_mse_y(src[0], &base_y, stride, x0, y0, uw, uh, inv_peak2);
            let rect = PixelRect::new(x0 as u32, y0 as u32, uw as u32, uh as u32);

            let damped_cand = if cur_unit.restoration_type == RESTORE_WIENER {
                let d = damp_wiener_unit(cur_unit, false);
                (d.wiener != cur_unit.wiener && !wiener_is_identity(&d.wiener)).then_some(d)
            } else {
                None
            };

            // Candidate 1: RESTORE_NONE (pre-LR post-CDEF pixels).
            none_y.resize(uw * uh, 0);
            for r in 0..uh {
                let s = (y0 + r) * stride + x0;
                none_y[r * uw..(r + 1) * uw].copy_from_slice(&cur[0][s..s + uw]);
            }
            let none_mse =
                block_mse_patch_y(src[0], stride, &none_y, uw, x0, y0, uw, uh, inv_peak2);

            let patch_buf = self.patch_buf.as_mut().expect("patch_buf");
            patch_buf.fill_from_yuv_patch(
                &none_y,
                uw,
                &base_u,
                &base_v,
                stride,
                stride,
                false,
                x0,
                y0,
                uw,
                uh,
                w,
                h,
                self.cfg.ss_x,
                self.cfg.ss_y,
                self.cfg.monochrome,
                bd,
                self.cfg.color,
            );

            if damped_cand.is_none() {
                // Single alternative (RESTORE_NONE only, e.g., SGRPROJ or
                // identity-damped Wiener): transactional `try_patch`.
                let patch_frame = patch_buf.as_frame_view();
                let mut accepted_loss = f64::INFINITY;
                let try_res = self.session.as_mut().expect("session active").try_patch(
                    rect,
                    &patch_frame,
                    eval_opts,
                    &mut |eval| {
                        let none_loss = select_rdo_loss(*eval, score_key)?;
                        if let Some(gain) = lr_candidate_gain(
                            rate_weight,
                            total_units,
                            cur_session_loss,
                            none_loss,
                            base_mse,
                            none_mse,
                            0.002,
                            lr_mse_weight,
                        ) && gain > tie_eps
                        {
                            accepted_loss = none_loss;
                            Ok(PatchDecision::Commit)
                        } else {
                            Ok(PatchDecision::Rollback)
                        }
                    },
                );
                let decision = match try_res {
                    Ok(d) => d,
                    Err(e) => return Err(self.stash_metric_err(e)),
                };
                if decision == PatchDecision::Commit {
                    for r in 0..uh {
                        let dst = (y0 + r) * stride + x0;
                        base_y[dst..dst + uw].copy_from_slice(&none_y[r * uw..(r + 1) * uw]);
                    }
                    outcome.units[0][uidx] = LrUnitInfo {
                        restoration_type: RESTORE_NONE,
                        ..cur_unit
                    };
                    cur_session_loss = accepted_loss;
                    changed += 1;
                }
                continue;
            }

            // Two alternatives (RESTORE_NONE + damped Wiener): `StagedPatchSession`
            // when available, else `with_probe_patch` + `with_apply_patch`.
            let damped = damped_cand.expect("checked Some above");
            if supports_staged {
                self.session
                    .as_mut()
                    .expect("session active")
                    .as_staged_mut()
                    .expect("staged checked")
                    .discard_staged();
            }

            let mut best_choice: Option<(LrUnitInfo, bool, f64)> = None; // (unit, is_damped, loss)
            let mut best_gain = 0.0f64;

            let none_frame = self.patch_buf.as_ref().expect("patch_buf").as_frame_view();
            if supports_staged {
                let stage_res = self
                    .session
                    .as_mut()
                    .expect("session active")
                    .as_staged_mut()
                    .expect("staged checked")
                    .stage_patch(rect, &none_frame, eval_opts, &mut |eval| {
                        let none_loss = select_rdo_loss(*eval, score_key)?;
                        if let Some(gain) = lr_candidate_gain(
                            rate_weight,
                            total_units,
                            cur_session_loss,
                            none_loss,
                            base_mse,
                            none_mse,
                            0.002,
                            lr_mse_weight,
                        ) && gain > best_gain + tie_eps
                        {
                            best_gain = gain;
                            best_choice = Some((
                                LrUnitInfo {
                                    restoration_type: RESTORE_NONE,
                                    ..cur_unit
                                },
                                false,
                                none_loss,
                            ));
                            Ok(StageDecision::KeepAsBest)
                        } else {
                            Ok(StageDecision::Discard)
                        }
                    });
                if let Err(e) = stage_res {
                    return Err(self.stash_metric_err(e));
                }
            } else {
                let mut none_loss = f64::INFINITY;
                let probe_res = self
                    .session
                    .as_mut()
                    .expect("session active")
                    .with_probe_patch(rect, &none_frame, eval_opts, &mut |eval| {
                        none_loss = select_rdo_loss(*eval, score_key)?;
                        Ok(())
                    });
                if let Err(e) = probe_res {
                    return Err(self.stash_metric_err(e));
                }
                if let Some(gain) = lr_candidate_gain(
                    rate_weight,
                    total_units,
                    cur_session_loss,
                    none_loss,
                    base_mse,
                    none_mse,
                    0.002,
                    lr_mse_weight,
                ) && gain > best_gain + tie_eps
                {
                    best_gain = gain;
                    best_choice = Some((
                        LrUnitInfo {
                            restoration_type: RESTORE_NONE,
                            ..cur_unit
                        },
                        false,
                        none_loss,
                    ));
                }
            }

            // Candidate 2: exact normative damped 0.5x Wiener filter on this unit.
            lr_filter.filter_wiener_unit(
                (v_start, v_end, h_start, h_end),
                &damped.wiener,
                &mut damped_y,
            );
            let dm_mse =
                block_mse_patch_y(src[0], stride, &damped_y, uw, x0, y0, uw, uh, inv_peak2);
            let patch_buf = self.patch_buf.as_mut().expect("patch_buf");
            patch_buf.fill_from_yuv_patch(
                &damped_y,
                uw,
                &base_u,
                &base_v,
                stride,
                stride,
                false,
                x0,
                y0,
                uw,
                uh,
                w,
                h,
                self.cfg.ss_x,
                self.cfg.ss_y,
                self.cfg.monochrome,
                bd,
                self.cfg.color,
            );
            let damp_frame = patch_buf.as_frame_view();

            if supports_staged {
                let stage_res = self
                    .session
                    .as_mut()
                    .expect("session active")
                    .as_staged_mut()
                    .expect("staged checked")
                    .stage_patch(rect, &damp_frame, eval_opts, &mut |eval| {
                        let damp_loss = select_rdo_loss(*eval, score_key)?;
                        if let Some(gain) = lr_candidate_gain(
                            rate_weight,
                            total_units,
                            cur_session_loss,
                            damp_loss,
                            base_mse,
                            dm_mse,
                            0.003,
                            lr_mse_weight,
                        ) && gain > best_gain + tie_eps
                        {
                            best_choice = Some((damped, true, damp_loss));
                            Ok(StageDecision::KeepAsBest)
                        } else {
                            Ok(StageDecision::Discard)
                        }
                    });
                if let Err(e) = stage_res {
                    return Err(self.stash_metric_err(e));
                }
            } else {
                let mut damp_loss = f64::INFINITY;
                let probe_res = self
                    .session
                    .as_mut()
                    .expect("session active")
                    .with_probe_patch(rect, &damp_frame, eval_opts, &mut |eval| {
                        damp_loss = select_rdo_loss(*eval, score_key)?;
                        Ok(())
                    });
                if let Err(e) = probe_res {
                    return Err(self.stash_metric_err(e));
                }
                if let Some(gain) = lr_candidate_gain(
                    rate_weight,
                    total_units,
                    cur_session_loss,
                    damp_loss,
                    base_mse,
                    dm_mse,
                    0.003,
                    lr_mse_weight,
                ) && gain > best_gain + tie_eps
                {
                    best_choice = Some((damped, true, damp_loss));
                }
            }

            if let Some((win_unit, is_damped, win_loss)) = best_choice {
                let win_pixels = if is_damped { &damped_y } else { &none_y };
                if supports_staged {
                    let commit_res = self
                        .session
                        .as_mut()
                        .expect("session active")
                        .as_staged_mut()
                        .expect("staged checked")
                        .commit_staged();
                    if let Err(e) = commit_res {
                        return Err(self.stash_metric_err(e));
                    }
                } else {
                    let patch_buf = self.patch_buf.as_mut().expect("patch_buf");
                    patch_buf.fill_from_yuv_patch(
                        win_pixels,
                        uw,
                        &base_u,
                        &base_v,
                        stride,
                        stride,
                        false,
                        x0,
                        y0,
                        uw,
                        uh,
                        w,
                        h,
                        self.cfg.ss_x,
                        self.cfg.ss_y,
                        self.cfg.monochrome,
                        bd,
                        self.cfg.color,
                    );
                    let win_frame = patch_buf.as_frame_view();
                    let apply_res = self
                        .session
                        .as_mut()
                        .expect("session active")
                        .with_apply_patch(rect, &win_frame, eval_opts, &mut |_| Ok(()));
                    if let Err(e) = apply_res {
                        return Err(self.stash_metric_err(e));
                    }
                }
                for r in 0..uh {
                    let dst = (y0 + r) * stride + x0;
                    base_y[dst..dst + uw].copy_from_slice(&win_pixels[r * uw..(r + 1) * uw]);
                }
                outcome.units[0][uidx] = win_unit;
                cur_session_loss = win_loss;
                changed += 1;
            }
        }

        // If every unit on plane 0 was turned off, clear frame_restoration_type[0]
        // so the frame header signals zero restoration overhead on plane 0.
        if changed > 0
            && outcome.units[0]
                .iter()
                .all(|u| u.restoration_type == RESTORE_NONE)
        {
            outcome.frame_restoration_type[0] = RESTORE_NONE;
            outcome.units[0].clear();
        }
        self.lr_final_loss = Some(cur_session_loss);
        self.final_loss = Some(cur_session_loss);
        Ok(changed)
    }
}

// ============================================================================
// Normative AV1 CDEF single-FB exact predictor (matches `cdef_frame` bit-exact)
// ============================================================================

/// Variance-adaptive luma primary strength (`aom-dsp/src/cdef/frame.rs:578`).
#[inline]
fn adjust_strength(strength: i32, var: i32) -> i32 {
    let i = if var >> 6 != 0 {
        (31 - ((var >> 6) as u32).leading_zeros() as i32).min(12)
    } else {
        0
    };
    if var != 0 {
        (strength * (4 + i) + 8) >> 4
    } else {
        0
    }
}

/// Halve a packed AV1 CDEF strength (`pri * 4 + sec_idx`), preserving valid
/// signaling ranges (`sec_idx == 3` encodes secondary strength `4`).
#[inline]
fn half_cdef_strength(packed: i32) -> i32 {
    let pri = packed / CDEF_SEC_STRENGTHS;
    let sec_idx = packed % CDEF_SEC_STRENGTHS;
    let sec_val = sec_idx + i32::from(sec_idx == 3);
    let new_pri = pri / 2;
    let new_sec_val = sec_val / 2;
    let new_sec_idx = (new_sec_val - i32::from(new_sec_val == 3)).min(3);
    new_pri * CDEF_SEC_STRENGTHS + new_sec_idx
}

struct CdefFbScratch {
    inbuf_y: Vec<u16>,
    inbuf_u: Vec<u16>,
    inbuf_v: Vec<u16>,
    dlist: [(usize, usize); 64],
    cdef_count: usize,
    dirs: [[i32; 8]; 8],
    chroma_dirs: [[i32; 8]; 8],
    vars: [[i32; 8]; 8],
    y_hsize: usize,
    y_vsize: usize,
    c_hsize: usize,
    c_vsize: usize,
}

impl CdefFbScratch {
    fn new() -> Self {
        let len = CDEF_BSTRIDE * (64 + 2 * CDEF_VB);
        Self {
            inbuf_y: vec![CDEF_VERY_LARGE as u16; len],
            inbuf_u: vec![CDEF_VERY_LARGE as u16; len],
            inbuf_v: vec![CDEF_VERY_LARGE as u16; len],
            dlist: [(0, 0); 64],
            cdef_count: 0,
            dirs: [[0; 8]; 8],
            chroma_dirs: [[0; 8]; 8],
            vars: [[0; 8]; 8],
            y_hsize: 0,
            y_vsize: 0,
            c_hsize: 0,
            c_vsize: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        deblocked: &[&[u16]; 3],
        skip: &[bool],
        stride: usize,
        mi_rows: i32,
        mi_cols: i32,
        nvfb: i32,
        nhfb: i32,
        fbr: i32,
        fbc: i32,
        num_planes: usize,
        ss_x: usize,
        ss_y: usize,
        bit_depth: i32,
    ) -> usize {
        let mi_row = fbr * 16;
        let mi_col = fbc * 16;
        let maxc = (mi_cols - mi_col).min(16);
        let maxr = (mi_rows - mi_row).min(16);
        let mut count = 0usize;
        let mut r = 0;
        while r < maxr {
            let mut c = 0;
            while c < maxc {
                let mut all_skip = true;
                'mi_chk: for dr in 0..2 {
                    for dc in 0..2 {
                        let mr = mi_row + r + dr;
                        let mc = mi_col + c + dc;
                        if mr < mi_rows && mc < mi_cols && !skip[(mr * mi_cols + mc) as usize] {
                            all_skip = false;
                            break 'mi_chk;
                        }
                    }
                }
                if !all_skip {
                    self.dlist[count] = ((r >> 1) as usize, (c >> 1) as usize);
                    count += 1;
                }
                c += 2;
            }
            r += 2;
        }
        self.cdef_count = count;
        if count == 0 {
            return 0;
        }

        let top_bound = fbr == 0;
        let bot_bound = fbr == nvfb - 1 || 16 * (fbr + 1) == mi_rows;
        let left_bound = fbc == 0;
        let right_bound = fbc == nhfb - 1 || 16 * (fbc + 1) == mi_cols;

        self.y_hsize = (maxc << 2) as usize;
        self.y_vsize = (maxr << 2) as usize;
        fill_cdef_inbuf(
            &mut self.inbuf_y,
            deblocked[0],
            stride,
            (mi_row << 2) as usize,
            (mi_col << 2) as usize,
            self.y_hsize,
            self.y_vsize,
            top_bound,
            bot_bound,
            left_bound,
            right_bound,
        );

        let coeff_shift = (bit_depth - 8).max(0);
        let in_base = CDEF_VB * CDEF_BSTRIDE + CDEF_HB;
        for bi in 0..count {
            let (by, bx) = self.dlist[bi];
            let pos = in_base + 8 * by * CDEF_BSTRIDE + 8 * bx;
            let (dir, var) = cdef_find_dir(&self.inbuf_y[pos..], CDEF_BSTRIDE, coeff_shift);
            self.dirs[by][bx] = dir;
            self.vars[by][bx] = var;
        }

        if num_planes > 1 {
            self.c_hsize = (maxc << (2 - ss_x as i32)) as usize;
            self.c_vsize = (maxr << (2 - ss_y as i32)) as usize;
            let c_roff = (mi_row << (2 - ss_y as i32)) as usize;
            let c_coff = (mi_col << (2 - ss_x as i32)) as usize;
            fill_cdef_inbuf(
                &mut self.inbuf_u,
                deblocked[1],
                stride,
                c_roff,
                c_coff,
                self.c_hsize,
                self.c_vsize,
                top_bound,
                bot_bound,
                left_bound,
                right_bound,
            );
            fill_cdef_inbuf(
                &mut self.inbuf_v,
                deblocked[2],
                stride,
                c_roff,
                c_coff,
                self.c_hsize,
                self.c_vsize,
                top_bound,
                bot_bound,
                left_bound,
                right_bound,
            );
            const CONV422: [i32; 8] = [7, 0, 2, 4, 5, 6, 6, 6];
            const CONV440: [i32; 8] = [1, 2, 2, 2, 3, 4, 6, 0];
            for bi in 0..count {
                let (by, bx) = self.dlist[bi];
                let d = self.dirs[by][bx];
                self.chroma_dirs[by][bx] = if ss_x != ss_y {
                    if ss_x != 0 {
                        CONV422[d as usize]
                    } else {
                        CONV440[d as usize]
                    }
                } else {
                    d
                };
            }
        }
        count
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_strength(
        &self,
        st_y: i32,
        st_uv: i32,
        cdef_damping: i32,
        num_planes: usize,
        ss_x: usize,
        ss_y: usize,
        bit_depth: i32,
        dst_y: &mut [u16],
        dst_u: &mut [u16],
        dst_v: &mut [u16],
    ) {
        let in_base = CDEF_VB * CDEF_BSTRIDE + CDEF_HB;
        let coeff_shift = (bit_depth - 8).max(0);
        let level_y = st_y / CDEF_SEC_STRENGTHS;
        let sec_y_raw = st_y % CDEF_SEC_STRENGTHS;
        let sec_y_adj = sec_y_raw + i32::from(sec_y_raw == 3);
        let pri_y = level_y << coeff_shift;
        let sec_y = sec_y_adj << coeff_shift;
        let damping_y = cdef_damping + coeff_shift;

        // Copy unfiltered luma first so skipped 8x8 blocks preserve deblocked pixels.
        for r in 0..self.y_vsize {
            let src_off = in_base + r * CDEF_BSTRIDE;
            dst_y[r * 64..r * 64 + self.y_hsize]
                .copy_from_slice(&self.inbuf_y[src_off..src_off + self.y_hsize]);
        }

        let is_zero_y = level_y == 0 && sec_y_adj == 0;
        let (level_uv, sec_uv_adj) = if num_planes > 1 {
            let l = st_uv / CDEF_SEC_STRENGTHS;
            let sr = st_uv % CDEF_SEC_STRENGTHS;
            (l, sr + i32::from(sr == 3))
        } else {
            (0, 0)
        };
        let is_zero_uv = level_uv == 0 && sec_uv_adj == 0;

        if !is_zero_y {
            for bi in 0..self.cdef_count {
                let (by, bx) = self.dlist[bi];
                let t = adjust_strength(pri_y, self.vars[by][bx]);
                let enable_pri = t != 0;
                let enable_sec = sec_y != 0;
                cdef_filter_block_16(
                    dst_y,
                    (by * 8) * 64 + (bx * 8),
                    64,
                    &self.inbuf_y,
                    in_base + (by * 8) * CDEF_BSTRIDE + (bx * 8),
                    t,
                    sec_y,
                    if pri_y != 0 { self.dirs[by][bx] } else { 0 },
                    damping_y,
                    damping_y,
                    coeff_shift,
                    8,
                    8,
                    enable_pri,
                    enable_sec,
                );
            }
        }

        if num_planes > 1 {
            let c_stride = 64 >> ss_x;
            for r in 0..self.c_vsize {
                let src_off = in_base + r * CDEF_BSTRIDE;
                dst_u[r * c_stride..r * c_stride + self.c_hsize]
                    .copy_from_slice(&self.inbuf_u[src_off..src_off + self.c_hsize]);
                dst_v[r * c_stride..r * c_stride + self.c_hsize]
                    .copy_from_slice(&self.inbuf_v[src_off..src_off + self.c_hsize]);
            }
            if !is_zero_uv {
                let pri_uv = level_uv << coeff_shift;
                let sec_uv = sec_uv_adj << coeff_shift;
                let damping_uv = cdef_damping + coeff_shift - 1;
                let bw_log2 = 3 - ss_x;
                let bh_log2 = 3 - ss_y;
                let block_w = 8 >> ss_x;
                let block_h = 8 >> ss_y;
                for bi in 0..self.cdef_count {
                    let (by, bx) = self.dlist[bi];
                    let dir = if pri_uv != 0 {
                        self.chroma_dirs[by][bx]
                    } else {
                        0
                    };
                    let d_off = (by << bh_log2) * c_stride + (bx << bw_log2);
                    let s_off = in_base + ((by * CDEF_BSTRIDE) << bh_log2) + (bx << bw_log2);
                    cdef_filter_block_16(
                        dst_u,
                        d_off,
                        c_stride,
                        &self.inbuf_u,
                        s_off,
                        pri_uv,
                        sec_uv,
                        dir,
                        damping_uv,
                        damping_uv,
                        coeff_shift,
                        block_w,
                        block_h,
                        pri_uv != 0,
                        sec_uv != 0,
                    );
                    cdef_filter_block_16(
                        dst_v,
                        d_off,
                        c_stride,
                        &self.inbuf_v,
                        s_off,
                        pri_uv,
                        sec_uv,
                        dir,
                        damping_uv,
                        damping_uv,
                        coeff_shift,
                        block_w,
                        block_h,
                        pri_uv != 0,
                        sec_uv != 0,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_cdef_inbuf(
    inbuf: &mut [u16],
    plane: &[u16],
    stride: usize,
    roffset: usize,
    coffset: usize,
    hsize: usize,
    vsize: usize,
    top_bound: bool,
    bot_bound: bool,
    left_bound: bool,
    right_bound: bool,
) {
    inbuf.fill(CDEF_VERY_LARGE as u16);
    let in_base = CDEF_VB * CDEF_BSTRIDE + CDEF_HB;
    let r_lo = if top_bound {
        0isize
    } else {
        -(CDEF_VB as isize)
    };
    let r_hi = if bot_bound {
        vsize as isize
    } else {
        (vsize + CDEF_VB) as isize
    };
    let c_lo = if left_bound {
        0isize
    } else {
        -(CDEF_HB as isize)
    };
    let c_hi = if right_bound {
        hsize as isize
    } else {
        (hsize + CDEF_HB) as isize
    };
    let copy_w = (c_hi - c_lo) as usize;
    for dy in r_lo..r_hi {
        let sy = (roffset as isize + dy) as usize;
        let sx = (coffset as isize + c_lo) as usize;
        let dst = (in_base as isize + dy * CDEF_BSTRIDE as isize + c_lo) as usize;
        inbuf[dst..dst + copy_w]
            .copy_from_slice(&plane[sy * stride + sx..sy * stride + sx + copy_w]);
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_cdef_planes(
    cur_y: &mut [u16],
    cur_u: &mut [u16],
    cur_v: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    cx0: usize,
    cy0: usize,
    cbw: usize,
    cbh: usize,
    num_planes: usize,
    patch_y: &[u16],
    patch_u: &[u16],
    patch_v: &[u16],
    c_blk_stride: usize,
) {
    for r in 0..bh {
        let dst = (y0 + r) * stride + x0;
        cur_y[dst..dst + bw].copy_from_slice(&patch_y[r * 64..r * 64 + bw]);
    }
    if num_planes > 1 {
        for r in 0..cbh {
            let dst = (cy0 + r) * stride + cx0;
            cur_u[dst..dst + cbw]
                .copy_from_slice(&patch_u[r * c_blk_stride..r * c_blk_stride + cbw]);
            cur_v[dst..dst + cbw]
                .copy_from_slice(&patch_v[r * c_blk_stride..r * c_blk_stride + cbw]);
        }
    }
}

// ============================================================================
// Normative AV1 Loop-Restoration single-unit exact predictor
// (matches `aom_dsp::restore::frame::loop_restoration_filter_frame` bit-exact)
// ============================================================================

/// Compute exact plane-0 restoration-unit rectangles matching AV1's
/// `foreach_rest_unit_in_plane` (`RESTORATION_UNIT_OFFSET = 8`, `1.5×` last-unit
/// absorption). Returns `(unit_idx, v_start, v_end, h_start, h_end)`.
fn lr_plane0_unit_rects(
    pw: i32,
    ph: i32,
    unit_size: i32,
    hu: i32,
) -> Vec<(usize, i32, i32, i32, i32)> {
    let ext_size = unit_size * 3 / 2;
    let voffset = RESTORATION_UNIT_OFFSET;
    let mut rects = Vec::new();
    let mut y0 = 0i32;
    let mut row_number = 0i32;
    while y0 < ph {
        let rem_h = ph - y0;
        let h = if rem_h < ext_size { rem_h } else { unit_size };
        let v_start = (y0 - voffset).max(0);
        let mut v_end = y0 + h;
        if v_end < ph {
            v_end -= voffset;
        }
        let mut x0 = 0i32;
        let mut j = 0i32;
        while x0 < pw {
            let rem_w = pw - x0;
            let w = if rem_w < ext_size { rem_w } else { unit_size };
            let uidx = (row_number * hu + j) as usize;
            rects.push((uidx, v_start, v_end, x0, x0 + w));
            x0 += w;
            j += 1;
        }
        y0 += h;
        row_number += 1;
    }
    rects
}

struct LrPlaneUnitFilter {
    pw: usize,
    ph: usize,
    w_stride: usize,
    bd: i32,
    optimized_lr: bool,
    src: Vec<u16>,
    bnd_above: Vec<u16>,
    bnd_below: Vec<u16>,
    bnd_stride: usize,
    tmp_above: [Vec<u16>; RESTORATION_BORDER],
    tmp_below: [Vec<u16>; RESTORATION_BORDER],
    wiener_temp: Vec<u16>,
}

impl LrPlaneUnitFilter {
    #[inline]
    fn at(w_stride: usize, r: isize, c: isize) -> usize {
        ((LR_MARGIN_V as isize + r) as usize) * w_stride + ((LR_MARGIN_H as isize + c) as usize)
    }

    fn new(
        cur: &[u16],
        deblocked: &[u16],
        stride: usize,
        pw: usize,
        ph: usize,
        bd: i32,
        optimized_lr: bool,
    ) -> Self {
        let mi_h = (ph as i32 + 7) & !7;
        let ext_h = RESTORATION_UNIT_OFFSET + mi_h;
        let num_stripes = ((ext_h + 63) / 64) as usize;
        let bnd_stride = (pw + 2 * RESTORATION_EXTRA_HORZ + 31) & !31;
        let mut bnd_above = vec![0u16; num_stripes * RESTORATION_CTX_VERT * bnd_stride];
        let mut bnd_below = vec![0u16; num_stripes * RESTORATION_CTX_VERT * bnd_stride];
        if !optimized_lr {
            save_lr_boundary_lines(
                &mut bnd_above,
                &mut bnd_below,
                bnd_stride,
                deblocked,
                stride,
                pw,
                ph,
                false,
            );
            save_lr_boundary_lines(
                &mut bnd_above,
                &mut bnd_below,
                bnd_stride,
                cur,
                stride,
                pw,
                ph,
                true,
            );
        }

        let w_stride = pw + 2 * LR_MARGIN_H;
        let mut src = vec![0u16; w_stride * (ph + 2 * LR_MARGIN_V)];
        for r in 0..ph {
            let dst = Self::at(w_stride, r as isize, 0);
            src[dst..dst + pw].copy_from_slice(&cur[r * stride..r * stride + pw]);
            let left = src[dst];
            let right = src[dst + pw - 1];
            src[dst - LR_MARGIN_H..dst].fill(left);
            src[dst + pw..dst + pw + LR_MARGIN_H].fill(right);
        }
        let top_row = Self::at(w_stride, 0, -(LR_MARGIN_H as isize));
        for m in 1..=LR_MARGIN_V {
            let dst = Self::at(w_stride, -(m as isize), -(LR_MARGIN_H as isize));
            src.copy_within(top_row..top_row + w_stride, dst);
        }
        let bot_row = Self::at(w_stride, ph as isize - 1, -(LR_MARGIN_H as isize));
        for m in 0..LR_MARGIN_V {
            let dst = Self::at(w_stride, (ph + m) as isize, -(LR_MARGIN_H as isize));
            src.copy_within(bot_row..bot_row + w_stride, dst);
        }

        Self {
            pw,
            ph,
            w_stride,
            bd,
            optimized_lr,
            src,
            bnd_above,
            bnd_below,
            bnd_stride,
            tmp_above: [Vec::new(), Vec::new(), Vec::new()],
            tmp_below: [Vec::new(), Vec::new(), Vec::new()],
            wiener_temp: Vec::new(),
        }
    }

    /// Filter a single plane-0 Wiener restoration unit `(v_start, v_end, h_start, h_end)`
    /// into tight `out_patch` (`(v_end - v_start) * (h_end - h_start)`), bit-exact
    /// with `aom_dsp::restore::frame::loop_restoration_filter_frame`.
    fn filter_wiener_unit(
        &mut self,
        limits: (i32, i32, i32, i32),
        wiener: &WienerInfoLr,
        out_patch: &mut Vec<u16>,
    ) {
        let (v_start, v_end, h_start, h_end) = limits;
        let unit_h = (v_end - v_start) as usize;
        let unit_w = (h_end - h_start) as usize;
        out_patch.resize(unit_h * unit_w, 0);

        let full_stripe_height = RESTORATION_PROC_UNIT_SIZE;
        let runit_offset = RESTORATION_UNIT_OFFSET;
        let line_width = unit_w + 2 * RESTORATION_EXTRA_HORZ;
        let data_x0 = h_start as isize - RESTORATION_EXTRA_HORZ as isize;
        let w_stride = self.w_stride;
        let _ = self.pw;

        let mut i = 0i32;
        while i < unit_h as i32 {
            let rs_v_start = v_start + i;
            let first_stripe_in_plane = rs_v_start == 0;
            let this_stripe_height = full_stripe_height
                - if first_stripe_in_plane {
                    runit_offset
                } else {
                    0
                };
            let last_stripe_in_plane = rs_v_start + this_stripe_height >= self.ph as i32;
            let copy_above = !first_stripe_in_plane;
            let copy_below = !last_stripe_in_plane;

            let frame_stripe = (rs_v_start + runit_offset) / full_stripe_height;
            let rsb_row = RESTORATION_CTX_VERT * frame_stripe as usize;
            let nominal_stripe_height =
                full_stripe_height - if frame_stripe == 0 { runit_offset } else { 0 };
            let sh = nominal_stripe_height.min(v_end - rs_v_start) as usize;
            let stripe_end = rs_v_start + sh as i32;

            // Swap stripe boundary rows into `self.src`, saving originals.
            if !self.optimized_lr {
                if copy_above {
                    for bi in 0..RESTORATION_BORDER {
                        let i_off = bi as isize - RESTORATION_BORDER as isize;
                        let buf_row = (rsb_row as isize
                            + (i_off + RESTORATION_CTX_VERT as isize).max(0))
                            as usize;
                        let buf0 = buf_row * self.bnd_stride + h_start as usize;
                        let d = Self::at(w_stride, rs_v_start as isize + i_off, data_x0);
                        let tmp = &mut self.tmp_above[bi];
                        tmp.clear();
                        tmp.extend_from_slice(&self.src[d..d + line_width]);
                        self.src[d..d + line_width]
                            .copy_from_slice(&self.bnd_above[buf0..buf0 + line_width]);
                    }
                }
                if copy_below {
                    for bi in 0..RESTORATION_BORDER {
                        let buf_row = rsb_row + bi.min(RESTORATION_CTX_VERT - 1);
                        let buf0 = buf_row * self.bnd_stride + h_start as usize;
                        let d = Self::at(w_stride, (stripe_end + bi as i32) as isize, data_x0);
                        let tmp = &mut self.tmp_below[bi];
                        tmp.clear();
                        tmp.extend_from_slice(&self.src[d..d + line_width]);
                        self.src[d..d + line_width]
                            .copy_from_slice(&self.bnd_below[buf0..buf0 + line_width]);
                    }
                }
            } else {
                if copy_above {
                    let d = Self::at(w_stride, rs_v_start as isize - 3, data_x0);
                    let s = Self::at(w_stride, rs_v_start as isize - 2, data_x0);
                    self.tmp_above[0].clear();
                    self.tmp_above[0].extend_from_slice(&self.src[d..d + line_width]);
                    self.src.copy_within(s..s + line_width, d);
                }
                if copy_below {
                    let d = Self::at(w_stride, stripe_end as isize + 2, data_x0);
                    let s = Self::at(w_stride, stripe_end as isize + 1, data_x0);
                    self.tmp_below[2].clear();
                    self.tmp_below[2].extend_from_slice(&self.src[d..d + line_width]);
                    self.src.copy_within(s..s + line_width, d);
                }
            }

            // Apply normative 7-tap separable Wiener convolution in 64-wide chunks.
            let src_row0 = Self::at(w_stride, rs_v_start as isize, h_start as isize);
            let dst_row0 = (i as usize) * unit_w;
            let mut j = 0usize;
            while j < unit_w {
                let cw = WIENER_MAX_CHUNK_W.min(unit_w - j);
                wiener_convolve_add_src_exact(
                    &self.src,
                    src_row0 + j,
                    w_stride,
                    out_patch,
                    dst_row0 + j,
                    unit_w,
                    &wiener.hfilter,
                    &wiener.vfilter,
                    cw,
                    sh,
                    self.bd,
                    &mut self.wiener_temp,
                );
                j += WIENER_MAX_CHUNK_W;
            }

            // Restore saved boundary rows back into `self.src`.
            if !self.optimized_lr {
                if copy_above {
                    for bi in 0..RESTORATION_BORDER {
                        let i_off = bi as isize - RESTORATION_BORDER as isize;
                        let d = Self::at(w_stride, rs_v_start as isize + i_off, data_x0);
                        self.src[d..d + line_width].copy_from_slice(&self.tmp_above[bi]);
                    }
                }
                if copy_below {
                    for bi in 0..RESTORATION_BORDER {
                        let d = Self::at(w_stride, (stripe_end + bi as i32) as isize, data_x0);
                        self.src[d..d + line_width].copy_from_slice(&self.tmp_below[bi]);
                    }
                }
            } else {
                if copy_above {
                    let d = Self::at(w_stride, rs_v_start as isize - 3, data_x0);
                    self.src[d..d + line_width].copy_from_slice(&self.tmp_above[0]);
                }
                if copy_below {
                    let d = Self::at(w_stride, stripe_end as isize + 2, data_x0);
                    self.src[d..d + line_width].copy_from_slice(&self.tmp_below[2]);
                }
            }

            i += sh as i32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn save_lr_boundary_lines(
    above: &mut [u16],
    below: &mut [u16],
    bnd_stride: usize,
    src: &[u16],
    src_stride: usize,
    plane_w: usize,
    plane_h: usize,
    after_cdef: bool,
) {
    let stripe_height = RESTORATION_PROC_UNIT_SIZE as usize;
    let stripe_off = RESTORATION_UNIT_OFFSET as usize;
    let mut stripe_idx = 0usize;
    loop {
        let y0 = (stripe_idx * stripe_height).saturating_sub(stripe_off);
        if y0 >= plane_h {
            break;
        }
        let y1 = ((stripe_idx + 1) * stripe_height - stripe_off).min(plane_h);
        let use_deblock_above = stripe_idx > 0;
        let use_deblock_below = y1 < plane_h;
        if !after_cdef {
            if use_deblock_above {
                save_deblock_lr_lines(
                    above,
                    bnd_stride,
                    src,
                    src_stride,
                    plane_w,
                    plane_h,
                    y0 - RESTORATION_CTX_VERT,
                    stripe_idx,
                );
            }
            if use_deblock_below {
                save_deblock_lr_lines(
                    below, bnd_stride, src, src_stride, plane_w, plane_h, y1, stripe_idx,
                );
            }
        } else {
            if !use_deblock_above {
                save_cdef_lr_lines(above, bnd_stride, src, src_stride, plane_w, y0, stripe_idx);
            }
            if !use_deblock_below {
                save_cdef_lr_lines(
                    below,
                    bnd_stride,
                    src,
                    src_stride,
                    plane_w,
                    y1 - 1,
                    stripe_idx,
                );
            }
        }
        stripe_idx += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn save_deblock_lr_lines(
    buf: &mut [u16],
    bnd_stride: usize,
    src: &[u16],
    src_stride: usize,
    plane_w: usize,
    plane_h: usize,
    row: usize,
    stripe: usize,
) {
    let row0 = RESTORATION_CTX_VERT * stripe;
    let lines = RESTORATION_CTX_VERT.min(plane_h - row);
    for i in 0..lines {
        let d = (row0 + i) * bnd_stride + RESTORATION_EXTRA_HORZ;
        buf[d..d + plane_w].copy_from_slice(&src[(row + i) * src_stride..][..plane_w]);
    }
    if lines == 1 {
        let s0 = row0 * bnd_stride + RESTORATION_EXTRA_HORZ;
        let d1 = (row0 + 1) * bnd_stride + RESTORATION_EXTRA_HORZ;
        buf.copy_within(s0..s0 + plane_w, d1);
    }
    extend_lr_lines(buf, row0, bnd_stride, plane_w);
}

fn save_cdef_lr_lines(
    buf: &mut [u16],
    bnd_stride: usize,
    src: &[u16],
    src_stride: usize,
    plane_w: usize,
    row: usize,
    stripe: usize,
) {
    let row0 = RESTORATION_CTX_VERT * stripe;
    let s = &src[row * src_stride..][..plane_w];
    for i in 0..RESTORATION_CTX_VERT {
        let d = (row0 + i) * bnd_stride + RESTORATION_EXTRA_HORZ;
        buf[d..d + plane_w].copy_from_slice(s);
    }
    extend_lr_lines(buf, row0, bnd_stride, plane_w);
}

fn extend_lr_lines(buf: &mut [u16], row0: usize, bnd_stride: usize, plane_w: usize) {
    for r in 0..RESTORATION_CTX_VERT {
        let base = (row0 + r) * bnd_stride + RESTORATION_EXTRA_HORZ;
        let first = buf[base];
        let last = buf[base + plane_w - 1];
        for e in 1..=RESTORATION_EXTRA_HORZ {
            buf[base - e] = first;
            buf[base + plane_w - 1 + e] = last;
        }
    }
}

/// Exact AV1 `av1_[highbd_]wiener_convolve_add_src` arithmetic (bit-exact with
/// `aom-dsp/src/restore/wiener.rs::wiener_scalar_into`).
#[allow(clippy::too_many_arguments)]
fn wiener_convolve_add_src_exact(
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    dst: &mut [u16],
    dst_off: usize,
    dst_stride: usize,
    hfilter: &[i16; 8],
    vfilter: &[i16; 8],
    w: usize,
    h: usize,
    bd: i32,
    temp: &mut Vec<u16>,
) {
    let mut round_0 = 3i32;
    let mut round_1 = 2 * WIENER_FILTER_BITS - round_0;
    let intbufrange = bd + WIENER_FILTER_BITS - round_0 + 2;
    if intbufrange > 16 {
        round_0 += intbufrange - 16;
        round_1 -= intbufrange - 16;
    }
    let intermediate_height = h + WIENER_SUBPEL_TAPS - 1;
    let need = intermediate_height * w;
    if temp.len() < need {
        temp.resize(need, 0);
    }

    let clamp_limit = 1i32 << (bd + 1 + WIENER_FILTER_BITS - round_0);
    let r0_half = (1i32 << round_0) >> 1;
    let r1_half = (1i32 << round_1) >> 1;
    let horiz_base = src_off as isize - 3 * src_stride as isize - 3;
    let h_bias = 1i32 << (bd + WIENER_FILTER_BITS - 1);
    for y in 0..intermediate_height {
        let row_s = (horiz_base + (y * src_stride) as isize) as usize;
        let t_row = y * w;
        for x in 0..w {
            let src_x = &src[row_s + x..row_s + x + WIENER_SUBPEL_TAPS];
            let mut sum = (i32::from(src_x[3]) << WIENER_FILTER_BITS) + h_bias;
            for k in 0..7 {
                sum += i32::from(src_x[k]) * i32::from(hfilter[k]);
            }
            temp[t_row + x] = ((sum + r0_half) >> round_0).clamp(0, clamp_limit - 1) as u16;
        }
    }

    let pixel_max = (1i32 << bd) - 1;
    let v_bias = 1i32 << (bd + round_1 - 1);
    for y in 0..h {
        let d_row = dst_off + y * dst_stride;
        for x in 0..w {
            let mut sum = (i32::from(temp[(y + 3) * w + x]) << WIENER_FILTER_BITS) - v_bias;
            for k in 0..7 {
                sum += i32::from(temp[(y + k) * w + x]) * i32::from(vfilter[k]);
            }
            dst[d_row + x] = ((sum + r1_half) >> round_1).clamp(0, pixel_max) as u16;
        }
    }
}

/// Damp Wiener filter taps halfway toward identity (`[0, 0, 0, 0, 0, 0, 0, 0]`
/// with implicit `+128` center tap), clamped strictly to AV1 syntax bounds.
fn damp_wiener_unit(mut u: LrUnitInfo, is_chroma: bool) -> LrUnitInfo {
    for filt in [&mut u.wiener.hfilter, &mut u.wiener.vfilter] {
        let t0 = if is_chroma {
            0
        } else {
            (filt[0] / 2).clamp(WIENER_FILT_TAP0_MINV as i16, WIENER_FILT_TAP0_MAXV as i16)
        };
        let t1 = (filt[1] / 2).clamp(WIENER_FILT_TAP1_MINV as i16, WIENER_FILT_TAP1_MAXV as i16);
        let t2 = (filt[2] / 2).clamp(WIENER_FILT_TAP2_MINV as i16, WIENER_FILT_TAP2_MAXV as i16);
        // `WienerInfoLr` stores the center offset WITHOUT the implicit +128 (`WIENER_FILT_STEP`).
        let center = -2 * (t0 + t1 + t2);
        *filt = [t0, t1, t2, center, t2, t1, t0, 0];
    }
    u
}

#[inline]
fn wiener_is_identity(w: &WienerInfoLr) -> bool {
    w.vfilter[0] == 0
        && w.vfilter[1] == 0
        && w.vfilter[2] == 0
        && w.hfilter[0] == 0
        && w.hfilter[1] == 0
        && w.hfilter[2] == 0
}

// ============================================================================
// Scale- & resolution-invariant acceptance & MSE helpers
// ============================================================================

#[inline]
fn cdef_candidate_gain(
    rate_weight: f64,
    total_fbs: f64,
    current_loss: f64,
    cand_loss: f64,
    base_mse: f64,
    cand_mse: f64,
) -> Option<f64> {
    if !cand_loss.is_finite() || !current_loss.is_finite() || cand_loss + 1e-9 >= current_loss {
        return None;
    }
    if rate_weight > 0.0 && current_loss > 0.0 {
        let local_psy_gain = total_fbs * (current_loss - cand_loss) / current_loss;
        let local_mse_cost = ((cand_mse - base_mse) / base_mse.max(1e-6)).max(0.0);
        let net_gain = local_psy_gain - (0.005 + 0.50 * local_mse_cost);
        let mse_ok = local_mse_cost <= 0.12 || local_psy_gain > 0.15;
        (mse_ok && net_gain > 0.0).then_some(net_gain)
    } else {
        Some(current_loss - cand_loss)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn lr_candidate_gain(
    rate_weight: f64,
    total_units: f64,
    current_loss: f64,
    cand_loss: f64,
    base_mse: f64,
    cand_mse: f64,
    hysteresis: f64,
    mse_weight: f64,
) -> Option<f64> {
    if !cand_loss.is_finite() || !current_loss.is_finite() || cand_loss + 1e-9 >= current_loss {
        return None;
    }
    if rate_weight > 0.0 && current_loss > 0.0 {
        let local_psy_gain = total_units * (current_loss - cand_loss) / current_loss;
        let local_mse_cost = ((cand_mse - base_mse) / base_mse.max(1e-6)).max(0.0);
        let net_gain = local_psy_gain - (hysteresis + mse_weight * local_mse_cost);
        let mse_ok = local_mse_cost <= 0.10 || local_psy_gain > 0.12;
        (mse_ok && net_gain > 0.0).then_some(net_gain)
    } else {
        Some(current_loss - cand_loss)
    }
}

fn current_session_loss<S: PatchSession>(
    session: &PreparedPatchSession<S>,
    score_key: Option<&str>,
) -> MetricResult<f64> {
    let mut out = f64::NAN;
    session.with_current(&mut |eval| {
        out = select_rdo_loss(*eval, score_key)?;
        Ok(())
    })?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn block_mse_y(
    src_y: &[u16],
    rec_y: &[u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    inv_peak2: f64,
) -> f64 {
    let mut sum = 0.0f64;
    for r in 0..bh {
        let off = (y0 + r) * stride + x0;
        for c in 0..bw {
            let d = f64::from(i32::from(src_y[off + c]) - i32::from(rec_y[off + c]));
            sum += d * d;
        }
    }
    sum * inv_peak2 / (bw * bh).max(1) as f64
}

#[allow(clippy::too_many_arguments)]
fn block_mse_patch_y(
    src_y: &[u16],
    src_stride: usize,
    patch_y: &[u16],
    patch_stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    inv_peak2: f64,
) -> f64 {
    let mut sum = 0.0f64;
    for r in 0..bh {
        let soff = (y0 + r) * src_stride + x0;
        let poff = r * patch_stride;
        for c in 0..bw {
            let d = f64::from(i32::from(src_y[soff + c]) - i32::from(patch_y[poff + c]));
            sum += d * d;
        }
    }
    sum * inv_peak2 / (bw * bh).max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdef_fb_predictor_matches_normative_cdef_frame_bit_exact() {
        // Test 8-bit & 10-bit across 4:2:0, 4:2:2, and 4:4:4 with odd non-64 dims,
        // including secondary strength `sec == 3 -> 4` on BOTH luma and chroma!
        for &(bd, ss_x, ss_y, w, h) in &[
            (8u8, 1usize, 1usize, 134usize, 130usize),
            (10, 1, 1, 134, 130),
            (8, 1, 0, 132, 98),
            (8, 0, 0, 96, 130),
        ] {
            let mi_cols = ((w + 7) & !7) as i32 / 4;
            let mi_rows = ((h + 7) & !7) as i32 / 4;
            let aw = (mi_cols * 4) as usize;
            let ah = (mi_rows * 4) as usize;
            let stride = aw + 16;
            let max_v = ((1u32 << bd) - 1) as u16;
            let make_plane = |seed: usize| -> Vec<u16> {
                let mut p = vec![0u16; stride * ah];
                for r in 0..ah {
                    for c in 0..aw {
                        let v = ((r * 37 + c * 53 + seed * 97 + ((r ^ c) * 19))
                            % (max_v as usize + 1)) as u16;
                        p[r * stride + c] = v;
                    }
                }
                p
            };
            let deblocked_y = make_plane(1);
            let deblocked_u = make_plane(2);
            let deblocked_v = make_plane(3);

            let nvfb = (mi_rows + 15) / 16;
            let nhfb = (mi_cols + 15) / 16;
            let mut skip = vec![false; (mi_rows * mi_cols) as usize];
            // Mark one 8x8 block skipped to verify skip handling parity.
            for dr in 0..2 {
                for dc in 0..2 {
                    skip[(dr * mi_cols + dc) as usize] = true;
                }
            }
            // Include `sec == 3` (`st % 4 == 3`, e.g. 15, 27, 3) and zero strengths.
            let mut cdef_strengths = [0i32; 8];
            let mut cdef_uv_strengths = [0i32; 8];
            cdef_strengths[0] = 15; // pri=3, sec=3->4
            cdef_strengths[1] = 27; // pri=6, sec=3->4
            cdef_strengths[2] = 0; // luma off, chroma on!
            cdef_strengths[3] = 40; // pri=10, sec=0
            cdef_uv_strengths[0] = 11; // pri=2, sec=3->4
            cdef_uv_strengths[1] = 0; // chroma off
            cdef_uv_strengths[2] = 19; // pri=4, sec=3->4
            cdef_uv_strengths[3] = 3; // pri=0, sec=3->4

            let mut unit_strength = vec![0i32; (nvfb * nhfb) as usize];
            for (i, u) in unit_strength.iter_mut().enumerate() {
                *u = (i % 4) as i32;
            }
            let damping = 5;

            // Ground truth via normative `cdef_frame`.
            let mut ref_y = deblocked_y.clone();
            let mut ref_u = deblocked_u.clone();
            let mut ref_v = deblocked_v.clone();
            aom_dsp::cdef::frame::cdef_frame(
                &mut ref_y,
                stride,
                &mut ref_u,
                &mut ref_v,
                stride,
                &aom_dsp::cdef::frame::CdefFrameParams {
                    mi_rows,
                    mi_cols,
                    num_planes: 3,
                    ss_x,
                    ss_y,
                    bit_depth: i32::from(bd),
                    damping,
                    cdef_strengths,
                    cdef_uv_strengths,
                    skip_txfm: &skip,
                    unit_strength: &unit_strength,
                },
            );

            // Per-FB prediction via `CdefFbScratch`.
            let mut pred_y = deblocked_y.clone();
            let mut pred_u = deblocked_u.clone();
            let mut pred_v = deblocked_v.clone();
            let mut scratch = CdefFbScratch::new();
            let c_blk_stride = 64 >> ss_x;
            let mut blk_y = vec![0u16; 64 * 64];
            let mut blk_u = vec![0u16; c_blk_stride * (64 >> ss_y)];
            let mut blk_v = vec![0u16; c_blk_stride * (64 >> ss_y)];
            for fbr in 0..nvfb {
                for fbc in 0..nhfb {
                    let si = unit_strength[(fbr * nhfb + fbc) as usize] as usize;
                    let cnt = scratch.prepare(
                        &[&deblocked_y, &deblocked_u, &deblocked_v],
                        &skip,
                        stride,
                        mi_rows,
                        mi_cols,
                        nvfb,
                        nhfb,
                        fbr,
                        fbc,
                        3,
                        ss_x,
                        ss_y,
                        i32::from(bd),
                    );
                    if cnt == 0 {
                        continue;
                    }
                    scratch.filter_strength(
                        cdef_strengths[si],
                        cdef_uv_strengths[si],
                        damping,
                        3,
                        ss_x,
                        ss_y,
                        i32::from(bd),
                        &mut blk_y,
                        &mut blk_u,
                        &mut blk_v,
                    );
                    let x0 = (fbc * 64) as usize;
                    let y0 = (fbr * 64) as usize;
                    let bw = scratch.y_hsize;
                    let bh = scratch.y_vsize;
                    let cx0 = x0 >> ss_x;
                    let cy0 = y0 >> ss_y;
                    let cbw = scratch.c_hsize;
                    let cbh = scratch.c_vsize;
                    commit_cdef_planes(
                        &mut pred_y,
                        &mut pred_u,
                        &mut pred_v,
                        stride,
                        x0,
                        y0,
                        bw,
                        bh,
                        cx0,
                        cy0,
                        cbw,
                        cbh,
                        3,
                        &blk_y,
                        &blk_u,
                        &blk_v,
                        c_blk_stride,
                    );
                }
            }

            for r in 0..h {
                assert_eq!(
                    &pred_y[r * stride..r * stride + w],
                    &ref_y[r * stride..r * stride + w],
                    "luma CDEF mismatch at bd={bd} ss=({ss_x},{ss_y}) row={r}"
                );
            }
            let cw = (w + ss_x) >> ss_x;
            let ch = (h + ss_y) >> ss_y;
            for r in 0..ch {
                assert_eq!(
                    &pred_u[r * stride..r * stride + cw],
                    &ref_u[r * stride..r * stride + cw],
                    "U chroma CDEF mismatch at bd={bd} ss=({ss_x},{ss_y}) row={r}"
                );
                assert_eq!(
                    &pred_v[r * stride..r * stride + cw],
                    &ref_v[r * stride..r * stride + cw],
                    "V chroma CDEF mismatch at bd={bd} ss=({ss_x},{ss_y}) row={r}"
                );
            }
        }
    }

    #[test]
    fn lr_unit_predictor_matches_normative_loop_restoration_bit_exact() {
        // Test multi-unit non-aligned frames (300x300 -> 2x2 units with offset 8 & 1.5x
        // last-unit absorption, plus 134x130) across 8/10/12-bit and optimized_lr false/true.
        for &(bd, w, h, unit_size, optimized_lr) in &[
            (8u8, 300usize, 300usize, 128i32, false),
            (10, 300, 300, 128, false),
            (12, 200, 200, 128, false),
            (8, 300, 300, 128, true),
            (8, 134, 130, 64, false),
        ] {
            let stride = w + 16;
            let max_v = ((1u32 << bd) - 1) as u16;
            let mut deblocked = vec![0u16; stride * h];
            let mut cur = vec![0u16; stride * h];
            for r in 0..h {
                for c in 0..w {
                    let v = ((r * 41 + c * 29 + ((r ^ c) * 17)) % (max_v as usize + 1)) as u16;
                    deblocked[r * stride + c] = v;
                    cur[r * stride + c] = v.saturating_add(((r + c) % 7) as u16).min(max_v);
                }
            }
            let lr_cfg = LrFrameConfig {
                frame_restoration_type: [RESTORE_WIENER, RESTORE_NONE, RESTORE_NONE],
                unit_size: [unit_size; 3],
                crop_width: w as i32,
                crop_height: h as i32,
                superres_denom: 0,
            };
            let (nh, nv) = lr_cfg.plane_units(0, 1, 1);
            let mut units = Vec::with_capacity((nh * nv) as usize);
            let base_unit = LrUnitInfo {
                restoration_type: RESTORE_WIENER,
                wiener: WienerInfoLr {
                    hfilter: [3, -11, 27, -2 * (3 - 11 + 27), 27, -11, 3, 0],
                    vfilter: [-2, -9, 21, -2 * (-2 - 9 + 21), 21, -9, -2, 0],
                },
                ..LrUnitInfo::default()
            };
            let damped = damp_wiener_unit(base_unit, false);
            // Verify damped center tap has NO +128 offset and stays within AV1 syntax bounds.
            for filt in [damped.wiener.hfilter, damped.wiener.vfilter] {
                assert_eq!(filt[3], -2 * (filt[0] + filt[1] + filt[2]));
                assert!(
                    (WIENER_FILT_TAP0_MINV as i16..=WIENER_FILT_TAP0_MAXV as i16)
                        .contains(&filt[0])
                );
                assert!(
                    (WIENER_FILT_TAP1_MINV as i16..=WIENER_FILT_TAP1_MAXV as i16)
                        .contains(&filt[1])
                );
                assert!(
                    (WIENER_FILT_TAP2_MINV as i16..=WIENER_FILT_TAP2_MAXV as i16)
                        .contains(&filt[2])
                );
            }
            for i in 0..(nh * nv) as usize {
                units.push(if i % 2 == 0 { base_unit } else { damped });
            }

            // Normative ground truth.
            let mut ref_y = cur.clone();
            let mut inputs = [LrPlaneInput {
                cur: &mut ref_y,
                deblocked: &deblocked,
                stride,
                units: &units,
            }];
            aom_dsp::restore::frame::loop_restoration_filter_frame(
                &mut inputs,
                &lr_cfg,
                1,
                1,
                i32::from(bd),
                optimized_lr,
            );

            // Single-unit predictor walk.
            let mut pred_y = cur.clone();
            let mut filter =
                LrPlaneUnitFilter::new(&cur, &deblocked, stride, w, h, i32::from(bd), optimized_lr);
            let rects = lr_plane0_unit_rects(w as i32, h as i32, unit_size, nh);
            assert_eq!(rects.len(), units.len());
            let mut patch = Vec::new();
            for (uidx, v_start, v_end, h_start, h_end) in rects {
                filter.filter_wiener_unit(
                    (v_start, v_end, h_start, h_end),
                    &units[uidx].wiener,
                    &mut patch,
                );
                let uw = (h_end - h_start) as usize;
                let uh = (v_end - v_start) as usize;
                for r in 0..uh {
                    let dst = (v_start as usize + r) * stride + h_start as usize;
                    pred_y[dst..dst + uw].copy_from_slice(&patch[r * uw..(r + 1) * uw]);
                }
            }

            for r in 0..h {
                assert_eq!(
                    &pred_y[r * stride..r * stride + w],
                    &ref_y[r * stride..r * stride + w],
                    "LR Wiener mismatch at bd={bd} {w}x{h} us={unit_size} opt={optimized_lr} row={r}"
                );
            }
        }
    }
}
