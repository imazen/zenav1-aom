//! Tier-3 `PatchSession`-guided CDEF and loop-restoration refinement.

use aom_dsp::cdef::{CDEF_BSTRIDE, cdef_filter_block_16, cdef_find_dir};
use aom_dsp::entropy::lr::{LrFrameConfig, LrUnitInfo, RESTORE_NONE, RESTORE_WIENER};
use aom_dsp::restore::frame::{LrPlaneInput, loop_restoration_filter_frame};
use aom_dsp::restore::pick::LrSearchOutcome;
use zenpixels::PixelRect;
use zenpsy_api::{EvalOpts, EvaluationRef, PatchSession, PreparePatchSession, PrepareReference};

use super::color::{color_space_for, patch_yuv_to_rgb_buf, yuv_planes_to_rgb_buf};
use super::config::PsyRdoConfig;
use crate::key_frame::{EncodeConfig, KeyFrameConfig, KeyFrameError};
use crate::pickcdef::CdefSearchResult;

// ============================================================================
// Tier 3: PatchSession CDEF + Loop Restoration refinement
// ============================================================================

/// Refine per-64×64 CDEF strength indices with a [`PreparePatchSession`] metric,
/// MSE-regularized hysteresis, and whole-frame `cdef_bits 0 -> 1` bit-cost guard.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_cdef_with_patch_session<P: PrepareReference>(
    metric: &P,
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
) -> Result<usize, KeyFrameError>
where
    P::Prepared: PreparePatchSession,
{
    let w = cfg.width;
    let h = cfg.height;
    let bd = cfg.bit_depth;
    let nb = cdef_res.nb_cdef_strengths;
    // Skip CDEF refinement when `cdef_bits == 0` (upgrading 0 -> 1 costs 1 bit
    // per coded 64x64 block + 12 header bits; keep CDEF strictly zero-overhead
    // unless stock already signaled multiple strengths, or when rate_weight==0).
    if nb <= 1 && psy_cfg.rate_weight > 0.0 {
        return Ok(0);
    }
    let nvfb = cdef_res.nvfb as usize;
    let nhfb = cdef_res.nhfb as usize;
    if nvfb == 0 || nhfb == 0 || cdef_res.unit_strength.len() != nvfb * nhfb {
        return Ok(0);
    }

    // Build baseline post-CDEF Y/U/V frame once.
    let mut cur_y = deblocked[0].to_vec();
    let mut cur_u = deblocked[1].to_vec();
    let mut cur_v = deblocked[2].to_vec();
    aom_dsp::cdef::frame::cdef_frame(
        &mut cur_y,
        stride,
        &mut cur_u,
        &mut cur_v,
        stride,
        &aom_dsp::cdef::frame::CdefFrameParams {
            mi_rows,
            mi_cols,
            num_planes: cfg.num_planes(),
            ss_x: cfg.ss_x,
            ss_y: cfg.ss_y,
            bit_depth: i32::from(bd),
            damping: cdef_res.cdef_damping,
            cdef_strengths: cdef_res.cdef_strengths,
            cdef_uv_strengths: cdef_res.cdef_uv_strengths,
            skip_txfm: skip,
            unit_strength: &cdef_res.unit_strength,
        },
    );

    let color_space = color_space_for(cfg.color, psy_cfg.recon_format);
    let src_rgb = yuv_planes_to_rgb_buf(
        src[0],
        src[1],
        src[2],
        stride,
        stride,
        w,
        h,
        cfg.ss_x,
        cfg.ss_y,
        cfg.monochrome,
        bd,
        cfg.color,
        psy_cfg.recon_format,
    );
    let base_rgb = yuv_planes_to_rgb_buf(
        &cur_y,
        &cur_u,
        &cur_v,
        stride,
        stride,
        w,
        h,
        cfg.ss_x,
        cfg.ss_y,
        cfg.monochrome,
        bd,
        cfg.color,
        psy_cfg.recon_format,
    );
    let Ok(prepared) = zenpsy_api::prepare_reference(
        metric,
        &src_rgb.as_frame_view(w as u32, h as u32, &color_space),
        EvalOpts::new(),
    ) else {
        return Ok(0);
    };
    let Ok(mut session) = prepared.prepare_patch_session(
        &base_rgb.as_frame_view(w as u32, h as u32, &color_space),
        EvalOpts::new(),
    ) else {
        return Ok(0);
    };
    let Some(mut cur_session_loss) = session_current_loss(&session, psy_cfg.score_key.as_deref())
    else {
        return Ok(0);
    };

    let inv_peak2 = 1.0 / (f64::from((1u32 << bd) - 1)).powi(2);
    let mut changed = 0usize;
    let coeff_shift = i32::from(bd) - 8;
    let mut inbuf = vec![aom_dsp::cdef::CDEF_VERY_LARGE as u16; CDEF_BSTRIDE * (64 + 4)];
    let mut cand_y_blk = vec![0u16; 64 * 64];

    for fbr in 0..nvfb {
        for fbc in 0..nhfb {
            opts.check_stop()?;
            let x0 = fbc * 64;
            let y0 = fbr * 64;
            if x0 >= w || y0 >= h {
                continue;
            }
            let bw = (w - x0).min(64);
            let bh = (h - y0).min(64);

            // Check if this 64x64 filter block has any non-skip 4x4 MI block.
            let mi_r0 = (fbr * 16) as i32;
            let mi_c0 = (fbc * 16) as i32;
            let mi_r1 = (mi_r0 + 16).min(mi_rows);
            let mi_c1 = (mi_c0 + 16).min(mi_cols);
            let mut has_active = false;
            'check_skip: for mr in mi_r0..mi_r1 {
                for mc in mi_c0..mi_c1 {
                    if !skip[(mr * mi_cols + mc) as usize] {
                        has_active = true;
                        break 'check_skip;
                    }
                }
            }
            if !has_active {
                continue;
            }

            let cur_idx = cdef_res.unit_strength[fbr * nhfb + fbc] as usize;
            let base_mse = block_mse_y(src[0], &cur_y, stride, x0, y0, bw, bh, inv_peak2);

            // Fill 64x64 + 2-px border from deblocked Y into `inbuf`.
            inbuf.fill(aom_dsp::cdef::CDEF_VERY_LARGE as u16);
            let in_base = 2 * CDEF_BSTRIDE + 8;
            let r_lo = if y0 >= 2 { -2isize } else { -(y0 as isize) };
            let r_hi = (bh as isize + 2).min((h - y0) as isize);
            let c_lo = if x0 >= 2 { -2isize } else { -(x0 as isize) };
            let c_hi = (bw as isize + 2).min((w - x0) as isize);
            for dy in r_lo..r_hi {
                let sy = (y0 as isize + dy) as usize;
                let dst_row = (in_base as isize + dy * CDEF_BSTRIDE as isize) as usize;
                for dx in c_lo..c_hi {
                    let sx = (x0 as isize + dx) as usize;
                    inbuf[(dst_row as isize + dx) as usize] = deblocked[0][sy * stride + sx];
                }
            }

            // Precompute 8x8 luma directions once for this 64x64 block.
            let mut dirs = [[0i32; 8]; 8];
            let mut vars = [[0i32; 8]; 8];
            for br in 0..(bh.div_ceil(8)) {
                for bc in 0..(bw.div_ceil(8)) {
                    let off = in_base + br * 8 * CDEF_BSTRIDE + bc * 8;
                    let (d, v) = cdef_find_dir(&inbuf[off..], CDEF_BSTRIDE, coeff_shift);
                    dirs[br][bc] = d;
                    vars[br][bc] = v;
                }
            }

            let mut best_idx = cur_idx;
            let mut best_obj = 0.0f64;
            let mut best_patch_y = Vec::new();
            let rect = PixelRect::new(x0 as u32, y0 as u32, bw as u32, bh as u32);

            for cand_idx in 0..nb {
                if cand_idx == cur_idx {
                    continue;
                }
                let st = cdef_res.cdef_strengths[cand_idx];
                let pri = (st >> 2) << coeff_shift;
                let sec = (st & 3) << coeff_shift;
                let damping = cdef_res.cdef_damping + coeff_shift;

                for br in 0..(bh.div_ceil(8)) {
                    for bc in 0..(bw.div_ceil(8)) {
                        let y_off = br * 8;
                        let x_off = bc * 8;
                        let dst_off = y_off * 64 + x_off;
                        let src_off = in_base + y_off * CDEF_BSTRIDE + x_off;
                        // Respect skip_txfm per 8x8 unit.
                        let u_mr0 = mi_r0 + (br as i32) * 2;
                        let u_mc0 = mi_c0 + (bc as i32) * 2;
                        let mut unit_active = false;
                        for dr in 0..2 {
                            for dc in 0..2 {
                                let mr = u_mr0 + dr;
                                let mc = u_mc0 + dc;
                                if mr < mi_rows
                                    && mc < mi_cols
                                    && !skip[(mr * mi_cols + mc) as usize]
                                {
                                    unit_active = true;
                                }
                            }
                        }
                        if !unit_active || (pri == 0 && sec == 0) {
                            for r in 0..8.min(bh - y_off) {
                                for c in 0..8.min(bw - x_off) {
                                    cand_y_blk[dst_off + r * 64 + c] =
                                        inbuf[src_off + r * CDEF_BSTRIDE + c];
                                }
                            }
                        } else {
                            let adj_pri = if vars[br][bc] > 0 {
                                (pri * (4 + ((vars[br][bc] >> 6).min(12))) + 8) >> 4
                            } else {
                                0
                            };
                            cdef_filter_block_16(
                                &mut cand_y_blk,
                                dst_off,
                                64,
                                &inbuf,
                                src_off,
                                adj_pri,
                                sec,
                                dirs[br][bc],
                                damping,
                                damping,
                                coeff_shift,
                                8,
                                8,
                                adj_pri > 0,
                                sec > 0,
                            );
                        }
                    }
                }

                // MSE-regularized hysteresis guard against anti-MSE sharpening.
                let cand_mse =
                    block_mse_patch_y(src[0], stride, &cand_y_blk, 64, x0, y0, bw, bh, inv_peak2);
                if psy_cfg.rate_weight > 0.0 && cand_mse > base_mse * 1.12 + 1e-6 {
                    continue;
                }

                let patch_rgb = patch_yuv_to_rgb_buf(
                    &cand_y_blk,
                    64,
                    &cur_u,
                    &cur_v,
                    stride,
                    x0,
                    y0,
                    bw,
                    bh,
                    cfg.ss_x,
                    cfg.ss_y,
                    cfg.monochrome,
                    bd,
                    cfg.color,
                    psy_cfg.recon_format,
                );
                let mut probed_loss = None;
                let probe_ok = session.with_probe_patch(
                    rect,
                    &patch_rgb.as_frame_view(bw as u32, bh as u32, &color_space),
                    EvalOpts::new(),
                    &mut |eval| {
                        probed_loss = extract_eval_loss(eval, psy_cfg.score_key.as_deref());
                        Ok(())
                    },
                );
                if probe_ok.is_err() {
                    continue;
                }
                let Some(p_loss) = probed_loss else {
                    continue;
                };
                let delta_psy = p_loss - cur_session_loss;
                // Require strict improvement with mild MSE regularization when rate_weight > 0.
                let mse_pen = if psy_cfg.rate_weight > 0.0 && base_mse > 1e-10 {
                    0.15 * ((cand_mse - base_mse).max(0.0) / base_mse) * delta_psy.abs().max(1e-4)
                } else {
                    0.0
                };
                let obj = delta_psy + mse_pen;
                if obj < best_obj - 1e-5 {
                    best_obj = obj;
                    best_idx = cand_idx;
                    best_patch_y = cand_y_blk.clone();
                }
            }

            if best_idx != cur_idx {
                let patch_rgb = patch_yuv_to_rgb_buf(
                    &best_patch_y,
                    64,
                    &cur_u,
                    &cur_v,
                    stride,
                    x0,
                    y0,
                    bw,
                    bh,
                    cfg.ss_x,
                    cfg.ss_y,
                    cfg.monochrome,
                    bd,
                    cfg.color,
                    psy_cfg.recon_format,
                );
                let _ = session.with_apply_patch(
                    rect,
                    &patch_rgb.as_frame_view(bw as u32, bh as u32, &color_space),
                    EvalOpts::new(),
                    &mut |eval| {
                        if let Some(l) = extract_eval_loss(eval, psy_cfg.score_key.as_deref()) {
                            cur_session_loss = l;
                        }
                        Ok(())
                    },
                );
                for r in 0..bh {
                    let dst = (y0 + r) * stride + x0;
                    cur_y[dst..dst + bw].copy_from_slice(&best_patch_y[r * 64..r * 64 + bw]);
                }
                cdef_res.unit_strength[fbr * nhfb + fbc] = best_idx as i32;
                changed += 1;
            }
        }
    }
    let _ = rdmult;
    Ok(changed)
}

/// Refine luma loop-restoration units (`RESTORE_WIENER` / `RESTORE_SGRPROJ` vs
/// `RESTORE_NONE` and `0.5×` damped Wiener) using a [`PreparePatchSession`]
/// metric with exact 20px border padding and MSE-regularized hysteresis.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_lr_with_patch_session<P: PrepareReference>(
    metric: &P,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    psy_cfg: &PsyRdoConfig,
    src: &[&[u16]; 3],
    deblocked: &[&[u16]; 3],
    cur: &[&[u16]; 3],
    stride: usize,
    outcome: &mut LrSearchOutcome,
    rdmult: i32,
) -> Result<usize, KeyFrameError>
where
    P::Prepared: PreparePatchSession,
{
    let ftype_y = outcome.frame_restoration_type[0];
    if ftype_y == RESTORE_NONE || outcome.units[0].is_empty() {
        return Ok(0);
    }
    let w = cfg.width;
    let h = cfg.height;
    let bd = cfg.bit_depth;
    let unit_size = outcome.unit_size as usize;
    let lr_cfg = LrFrameConfig {
        frame_restoration_type: outcome.frame_restoration_type,
        unit_size: [outcome.unit_size; 3],
        crop_width: w as i32,
        crop_height: h as i32,
        superres_denom: 0,
    };
    let (nh_i, nv_i) = lr_cfg.plane_units(0, cfg.ss_x, cfg.ss_y);
    let (nh, nv) = (nh_i as usize, nv_i as usize);
    if nh == 0 || nv == 0 || outcome.units[0].len() != nh * nv {
        return Ok(0);
    }

    // Apply stock loop restoration to produce exact baseline reconstruction.
    let mut base_y = cur[0].to_vec();
    let mut base_u = cur[1].to_vec();
    let mut base_v = cur[2].to_vec();
    let optimized_lr = !cfg.enable_cdef;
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
        inputs.truncate(cfg.num_planes());
        loop_restoration_filter_frame(
            &mut inputs,
            &lr_cfg,
            cfg.ss_x,
            cfg.ss_y,
            i32::from(bd),
            optimized_lr,
        );
    }

    let color_space = color_space_for(cfg.color, psy_cfg.recon_format);
    let src_rgb = yuv_planes_to_rgb_buf(
        src[0],
        src[1],
        src[2],
        stride,
        stride,
        w,
        h,
        cfg.ss_x,
        cfg.ss_y,
        cfg.monochrome,
        bd,
        cfg.color,
        psy_cfg.recon_format,
    );
    let base_rgb = yuv_planes_to_rgb_buf(
        &base_y,
        &base_u,
        &base_v,
        stride,
        stride,
        w,
        h,
        cfg.ss_x,
        cfg.ss_y,
        cfg.monochrome,
        bd,
        cfg.color,
        psy_cfg.recon_format,
    );
    let Ok(prepared) = zenpsy_api::prepare_reference(
        metric,
        &src_rgb.as_frame_view(w as u32, h as u32, &color_space),
        EvalOpts::new(),
    ) else {
        return Ok(0);
    };
    let Ok(mut session) = prepared.prepare_patch_session(
        &base_rgb.as_frame_view(w as u32, h as u32, &color_space),
        EvalOpts::new(),
    ) else {
        return Ok(0);
    };
    let Some(mut cur_session_loss) = session_current_loss(&session, psy_cfg.score_key.as_deref())
    else {
        return Ok(0);
    };

    let inv_peak2 = 1.0 / (f64::from((1u32 << bd) - 1)).powi(2);
    let mut changed = 0usize;

    for ur in 0..nv {
        let y0 = ur * unit_size;
        let y1 = if ur + 1 == nv {
            h
        } else {
            (y0 + unit_size).min(h)
        };
        if y0 >= y1 {
            continue;
        }
        let uh = y1 - y0;
        for uc in 0..nh {
            opts.check_stop()?;
            let x0 = uc * unit_size;
            let x1 = if uc + 1 == nh {
                w
            } else {
                (x0 + unit_size).min(w)
            };
            if x0 >= x1 {
                continue;
            }
            let uw = x1 - x0;
            let uidx = ur * nh + uc;
            let cur_unit = outcome.units[0][uidx];
            if cur_unit.restoration_type == RESTORE_NONE {
                continue;
            }

            let base_mse = block_mse_y(src[0], &base_y, stride, x0, y0, uw, uh, inv_peak2);
            let rect = PixelRect::new(x0 as u32, y0 as u32, uw as u32, uh as u32);

            let mut best_unit = cur_unit;
            let mut best_obj = 0.0f64;
            let mut best_patch_y: Option<Vec<u16>> = None;

            // Candidate 1: RESTORE_NONE (saves signaling bits and removes filter blur/ringing).
            let mut none_y = vec![0u16; uw * uh];
            for r in 0..uh {
                let s = (y0 + r) * stride + x0;
                none_y[r * uw..(r + 1) * uw].copy_from_slice(&cur[0][s..s + uw]);
            }
            let none_mse =
                block_mse_patch_y(src[0], stride, &none_y, uw, x0, y0, uw, uh, inv_peak2);
            if psy_cfg.rate_weight <= 0.0 || none_mse <= base_mse * 1.10 + 1e-6 {
                let patch_rgb = patch_yuv_to_rgb_buf(
                    &none_y,
                    uw,
                    &base_u,
                    &base_v,
                    stride,
                    x0,
                    y0,
                    uw,
                    uh,
                    cfg.ss_x,
                    cfg.ss_y,
                    cfg.monochrome,
                    bd,
                    cfg.color,
                    psy_cfg.recon_format,
                );
                let mut probed_loss = None;
                if session
                    .with_probe_patch(
                        rect,
                        &patch_rgb.as_frame_view(uw as u32, uh as u32, &color_space),
                        EvalOpts::new(),
                        &mut |eval| {
                            probed_loss = extract_eval_loss(eval, psy_cfg.score_key.as_deref());
                            Ok(())
                        },
                    )
                    .is_ok()
                    && let Some(p_loss) = probed_loss
                {
                    let delta_psy = p_loss - cur_session_loss;
                    let mse_pen = if psy_cfg.rate_weight > 0.0 && base_mse > 1e-10 {
                        0.15 * ((none_mse - base_mse).max(0.0) / base_mse)
                            * delta_psy.abs().max(1e-4)
                    } else {
                        0.0
                    };
                    let obj = delta_psy + mse_pen;
                    if obj < best_obj - 1e-5 {
                        best_obj = obj;
                        best_unit = LrUnitInfo {
                            restoration_type: RESTORE_NONE,
                            ..cur_unit
                        };
                        best_patch_y = Some(none_y);
                    }
                }
            }

            // Candidate 2: damped 0.5x Wiener taps (if stock unit is WIENER).
            if cur_unit.restoration_type == RESTORE_WIENER {
                let damped = damp_wiener_unit(cur_unit);
                if damped.wiener.vfilter != cur_unit.wiener.vfilter
                    || damped.wiener.hfilter != cur_unit.wiener.hfilter
                {
                    let damped_y = apply_wiener_unit_padded(
                        cur[0],
                        stride,
                        w,
                        h,
                        x0,
                        y0,
                        uw,
                        uh,
                        bd,
                        &damped.wiener.hfilter,
                        &damped.wiener.vfilter,
                    );
                    let dm_mse =
                        block_mse_patch_y(src[0], stride, &damped_y, uw, x0, y0, uw, uh, inv_peak2);
                    if psy_cfg.rate_weight <= 0.0 || dm_mse <= base_mse * 1.10 + 1e-6 {
                        let patch_rgb = patch_yuv_to_rgb_buf(
                            &damped_y,
                            uw,
                            &base_u,
                            &base_v,
                            stride,
                            x0,
                            y0,
                            uw,
                            uh,
                            cfg.ss_x,
                            cfg.ss_y,
                            cfg.monochrome,
                            bd,
                            cfg.color,
                            psy_cfg.recon_format,
                        );
                        let mut probed_loss = None;
                        if session
                            .with_probe_patch(
                                rect,
                                &patch_rgb.as_frame_view(uw as u32, uh as u32, &color_space),
                                EvalOpts::new(),
                                &mut |eval| {
                                    probed_loss =
                                        extract_eval_loss(eval, psy_cfg.score_key.as_deref());
                                    Ok(())
                                },
                            )
                            .is_ok()
                            && let Some(p_loss) = probed_loss
                        {
                            let delta_psy = p_loss - cur_session_loss;
                            let mse_pen = if psy_cfg.rate_weight > 0.0 && base_mse > 1e-10 {
                                0.15 * ((dm_mse - base_mse).max(0.0) / base_mse)
                                    * delta_psy.abs().max(1e-4)
                            } else {
                                0.0
                            };
                            let obj = delta_psy + mse_pen;
                            if obj < best_obj - 1e-5 {
                                best_unit = damped;
                                best_patch_y = Some(damped_y);
                            }
                        }
                    }
                }
            }

            if let Some(win_y) = best_patch_y {
                let patch_rgb = patch_yuv_to_rgb_buf(
                    &win_y,
                    uw,
                    &base_u,
                    &base_v,
                    stride,
                    x0,
                    y0,
                    uw,
                    uh,
                    cfg.ss_x,
                    cfg.ss_y,
                    cfg.monochrome,
                    bd,
                    cfg.color,
                    psy_cfg.recon_format,
                );
                let _ = session.with_apply_patch(
                    rect,
                    &patch_rgb.as_frame_view(uw as u32, uh as u32, &color_space),
                    EvalOpts::new(),
                    &mut |eval| {
                        if let Some(l) = extract_eval_loss(eval, psy_cfg.score_key.as_deref()) {
                            cur_session_loss = l;
                        }
                        Ok(())
                    },
                );
                for r in 0..uh {
                    let dst = (y0 + r) * stride + x0;
                    base_y[dst..dst + uw].copy_from_slice(&win_y[r * uw..(r + 1) * uw]);
                }
                outcome.units[0][uidx] = best_unit;
                changed += 1;
            }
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
    let _ = rdmult;
    Ok(changed)
}

fn damp_wiener_unit(mut u: LrUnitInfo) -> LrUnitInfo {
    // AV1 symmetric 7-tap Wiener filter: taps [0, 1, 2, center, 2, 1, 0],
    // sum == 128 (`WIENER_FILT_STEP`), center = 128 - 2*(t0 + t1 + t2).
    for filt in [&mut u.wiener.hfilter, &mut u.wiener.vfilter] {
        let t0 = filt[0] / 2;
        let t1 = filt[1] / 2;
        let t2 = filt[2] / 2;
        let center = 128 - 2 * (t0 + t1 + t2);
        *filt = [t0, t1, t2, center, t2, t1, t0, 0];
    }
    u
}

/// Apply 7-tap separable symmetric AV1 Wiener filter on a `[x0..x0+uw, y0..y0+uh]`
/// region with exact 20px border padding so border taps never read stale halo samples.
#[allow(clippy::too_many_arguments)]
fn apply_wiener_unit_padded(
    src: &[u16],
    stride: usize,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    uw: usize,
    uh: usize,
    bd: u8,
    hfilter: &[i16; 8],
    vfilter: &[i16; 8],
) -> Vec<u16> {
    let pad = 20usize;
    let pw = uw + 2 * pad;
    let ph = uh + 2 * pad;
    let mut padded = vec![0i32; pw * ph];
    for py in 0..ph {
        let sy = (y0 as isize + py as isize - pad as isize).clamp(0, h as isize - 1) as usize;
        for px in 0..pw {
            let sx = (x0 as isize + px as isize - pad as isize).clamp(0, w as isize - 1) as usize;
            padded[py * pw + px] = i32::from(src[sy * stride + sx]);
        }
    }
    let max_val = (1i32 << bd) - 1;
    let mut horiz = vec![0i32; uw * (uh + 6)];
    for r in 0..(uh + 6) {
        let pr = pad - 3 + r;
        for c in 0..uw {
            let pc = pad + c;
            let mut sum = 0i32;
            for k in 0..7 {
                sum += i32::from(hfilter[k]) * padded[pr * pw + pc + k - 3];
            }
            horiz[r * uw + c] = (sum + 64) >> 7;
        }
    }
    let mut out = vec![0u16; uw * uh];
    for r in 0..uh {
        for c in 0..uw {
            let mut sum = 0i32;
            for k in 0..7 {
                sum += i32::from(vfilter[k]) * horiz[(r + k) * uw + c];
            }
            out[r * uw + c] = ((sum + 64) >> 7).clamp(0, max_val) as u16;
        }
    }
    out
}

fn extract_eval_loss(eval: &EvaluationRef<'_>, score_key: Option<&str>) -> Option<f64> {
    let item = match score_key {
        Some(k) => eval.score(k)?,
        None => eval.primary_score()?,
    };
    item.loss()
}

fn session_current_loss<S: PatchSession>(session: &S, score_key: Option<&str>) -> Option<f64> {
    let mut loss = None;
    let _ = session.with_current(&mut |eval| {
        loss = extract_eval_loss(eval, score_key);
        Ok(())
    });
    loss
}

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
