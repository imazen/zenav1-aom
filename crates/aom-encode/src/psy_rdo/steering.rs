//! Tier-2 Lagrangian marginal sensitivity, bit-mass centering, and spatial map pooling.

use aom_dsp::quant::av1_ac_quant_qtx;
use zenpsy_api::{MapView, MetricError, ScoreScale};

/// Damping floor added to normalized block MSE in the Lagrangian marginal
/// sensitivity ratio `d_norm / (m_norm + delta) * lam_norm`.
const SENSITIVITY_MSE_DELTA: f64 = 0.05;

// ============================================================================
// Tier 2: Lagrangian marginal sensitivity + active bit-mass centering
// ============================================================================

/// Compute exact per-16×16 and per-SB normalized luma MSE in `[0, 1]` scale.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_b16_and_sb_mse(
    src_y: &[u16],
    src_stride: usize,
    rec_y: &[u16],
    rec_stride: usize,
    w: usize,
    h: usize,
    bd: u8,
    b16_cols: usize,
    b16_rows: usize,
    sb_px: usize,
    sb_cols: usize,
    sb_rows: usize,
) -> (Vec<f64>, Vec<f64>) {
    let inv_peak = 1.0 / f64::from((1u32 << bd) - 1);
    let inv_peak2 = inv_peak * inv_peak;
    let mut b16_sum = vec![0.0f64; b16_cols * b16_rows];
    let mut b16_cnt = vec![0u32; b16_cols * b16_rows];
    let mut sb_sum = vec![0.0f64; sb_cols * sb_rows];
    let mut sb_cnt = vec![0u32; sb_cols * sb_rows];

    for y in 0..h {
        let srow = &src_y[y * src_stride..y * src_stride + w];
        let rrow = &rec_y[y * rec_stride..y * rec_stride + w];
        let br = y / 16;
        let sr = y / sb_px;
        for x in 0..w {
            let diff = f64::from(i32::from(srow[x]) - i32::from(rrow[x]));
            let sq = diff * diff * inv_peak2;
            let bi = br * b16_cols + (x / 16);
            b16_sum[bi] += sq;
            b16_cnt[bi] += 1;
            let si = sr * sb_cols + (x / sb_px);
            sb_sum[si] += sq;
            sb_cnt[si] += 1;
        }
    }
    for i in 0..b16_sum.len() {
        if b16_cnt[i] > 0 {
            b16_sum[i] /= f64::from(b16_cnt[i]);
        }
    }
    for i in 0..sb_sum.len() {
        if sb_cnt[i] > 0 {
            sb_sum[i] /= f64::from(sb_cnt[i]);
        }
    }
    (b16_sum, sb_sum)
}

/// Compute active-block Lagrangian marginal sensitivity:
/// - `LinearEnergy` / unspecified (`d ∝ amp²`, matching `MSE ∝ amp²`):
///   `sens_i = (d_i / mean_d_act) / (m_i / mean_m_act + 0.05) * (lam_i / lam_geo)`
/// - `PerceptualDistance` (`d ∝ amp¹`, matched against `RMSE = sqrt(MSE) ∝ amp¹`):
///   `sens_i = (d_i / mean_d_act) / (sqrt(m_i / mean_m_act) + 0.05) * sqrt(lam_i / lam_geo)`
///
/// Also returns active bit-mass weights `sqrt(m_i / mean_m_act)`.
fn compute_lagrangian_sensitivity(
    densities: &[f64],
    mses: &[f64],
    cur_lambdas: &[f64],
    is_perceptual_distance: bool,
) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let n = densities.len().min(mses.len()).min(cur_lambdas.len());
    let mut sens = vec![1.0f64; n];
    let mut weights = vec![0.0f64; n];
    let mut active = vec![false; n];
    if n == 0 {
        return (sens, weights, active);
    }

    let mut pos_d_sum = 0.0f64;
    let mut pos_d_cnt = 0usize;
    for &d in &densities[..n] {
        if d.is_finite() && d > 0.0 {
            pos_d_sum += d;
            pos_d_cnt += 1;
        }
    }
    if pos_d_cnt == 0 {
        return (sens, weights, active);
    }
    let d_floor = (pos_d_sum / (pos_d_cnt as f64) * 1e-4).max(1e-12);
    let m_floor = 1e-8;

    let mut sum_d = 0.0f64;
    let mut sum_m = 0.0f64;
    let mut sum_lam_ln = 0.0f64;
    let mut n_act = 0usize;
    for i in 0..n {
        let d = densities[i];
        let m = mses[i];
        if d.is_finite() && m.is_finite() && d >= d_floor && m >= m_floor {
            active[i] = true;
            sum_d += d;
            sum_m += m;
            sum_lam_ln += cur_lambdas[i].clamp(0.05, 20.0).ln();
            n_act += 1;
        }
    }
    if n_act == 0 {
        return (sens, weights, active);
    }
    let mean_d = (sum_d / (n_act as f64)).max(1e-12);
    let mean_m = (sum_m / (n_act as f64)).max(1e-12);
    let geo_lam = (sum_lam_ln / (n_act as f64)).exp().max(1e-6);

    for i in 0..n {
        if !active[i] {
            continue;
        }
        let d_norm = densities[i] / mean_d;
        let m_norm = mses[i] / mean_m;
        let lam_norm = cur_lambdas[i].clamp(0.05, 20.0) / geo_lam;
        let s = if is_perceptual_distance {
            (d_norm / (m_norm.sqrt() + SENSITIVITY_MSE_DELTA)) * lam_norm.sqrt()
        } else {
            (d_norm / (m_norm + SENSITIVITY_MSE_DELTA)) * lam_norm
        };
        sens[i] = s.clamp(0.05, 20.0);
        weights[i] = m_norm.sqrt().max(1e-3);
    }
    (sens, weights, active)
}

/// Update per-16×16 `rdmult` multipliers in place (high sensitivity -> lower
/// `rdmult` -> finer coding / more bits; low sensitivity -> higher `rdmult`).
pub(super) fn update_rdmult_factors(
    factors: &mut [f64],
    densities: &[f64],
    mses: &[f64],
    is_perceptual_distance: bool,
    strength: f64,
    max_factor: f64,
    rate_lambda_bias: f64,
) {
    let n = factors.len();
    if n == 0 || strength <= 0.0 {
        return;
    }
    let (sens, weights, active) =
        compute_lagrangian_sensitivity(densities, mses, factors, is_perceptual_distance);

    // Center `ln(sens)` over active bit-mass so spatial redistribution is
    // zero-mean in active log-space before adding closed-loop rate bias.
    let mut sum_w = 0.0f64;
    let mut sum_w_ln = 0.0f64;
    for i in 0..n {
        if active[i] {
            sum_w += weights[i];
            sum_w_ln += weights[i] * sens[i].ln();
        }
    }
    if sum_w <= 0.0 {
        return;
    }
    let mean_ln_sens = sum_w_ln / sum_w;

    let ln_max = max_factor.max(1.05).ln();
    let mut next_ln = vec![0.0f64; n];
    let mut sum_bw = 0.0f64;
    let mut sum_bw_ln = 0.0f64;
    for i in 0..n {
        let cur_ln = factors[i].clamp(1.0 / max_factor, max_factor).ln();
        let updated = if active[i] {
            // High sensitivity (`sens > mean`) -> LOWER rdmult (negative delta).
            (cur_ln - strength * (sens[i].ln() - mean_ln_sens)).clamp(-ln_max, ln_max)
        } else {
            cur_ln
        };
        next_ln[i] = updated;
        if active[i] {
            sum_bw += weights[i];
            sum_bw_ln += weights[i] * updated;
        }
    }
    let mean_next_ln = if sum_bw > 0.0 {
        sum_bw_ln / sum_bw
    } else {
        0.0
    };
    let shift = -mean_next_ln + rate_lambda_bias;
    for i in 0..n {
        let v = if active[i] {
            (next_ln[i] + shift).clamp(-ln_max, ln_max).exp()
        } else {
            (next_ln[i] + rate_lambda_bias).clamp(-ln_max, ln_max).exp()
        };
        factors[i] = v;
    }
}

/// Update per-SB qindex targets using Lagrangian sensitivity + bit-mass
/// centering + optional `base_qindex` iso-bitrate recentering.
#[allow(clippy::too_many_arguments)]
pub(super) fn update_sb_qindexes(
    sb_q: &mut [i32],
    sb_d: &[f64],
    sb_mse: &[f64],
    is_perceptual_distance: bool,
    base_q_nominal: i32,
    bd: u8,
    strength: f64,
    max_dq: i32,
    delta_q_res: i32,
    rate_qstep_bias: f64,
    recenter_base: bool,
) -> i32 {
    let n = sb_q.len();
    if n == 0 {
        return base_q_nominal;
    }
    let base_qstep = f64::from(av1_ac_quant_qtx(base_q_nominal, 0, bd)).max(1.0);
    let cur_lams: Vec<f64> = sb_q
        .iter()
        .map(|&q| {
            let qs = f64::from(av1_ac_quant_qtx(q.clamp(1, 255), 0, bd)).max(1.0);
            (qs / base_qstep).powi(2)
        })
        .collect();
    let (sens, weights, active) =
        compute_lagrangian_sensitivity(sb_d, sb_mse, &cur_lams, is_perceptual_distance);

    let mut sum_w = 0.0f64;
    let mut sum_w_ln = 0.0f64;
    for i in 0..n {
        if active[i] {
            sum_w += weights[i];
            sum_w_ln += weights[i] * sens[i].ln();
        }
    }
    if sum_w <= 0.0 {
        return base_q_nominal;
    }
    let mean_ln_sens = sum_w_ln / sum_w;

    let mut target_ln_qs = vec![0.0f64; n];
    let mut sum_bw = 0.0f64;
    let mut sum_bw_ln = 0.0f64;
    for i in 0..n {
        let cur_qs = f64::from(av1_ac_quant_qtx(sb_q[i].clamp(1, 255), 0, bd)).max(1.0);
        let rel_ln = (cur_qs / base_qstep).ln();
        let next_rel = if active[i] {
            // High sensitivity -> LOWER qstep (finer quantization).
            rel_ln - 0.5 * strength * (sens[i].ln() - mean_ln_sens)
        } else {
            rel_ln
        };
        target_ln_qs[i] = next_rel;
        if active[i] {
            sum_bw += weights[i];
            sum_bw_ln += weights[i] * next_rel;
        }
    }
    let mean_rel = if sum_bw > 0.0 {
        sum_bw_ln / sum_bw
    } else {
        0.0
    };
    let new_base = if recenter_base {
        let recentered_qs = base_qstep * rate_qstep_bias.exp();
        qindex_closest_to_ac_qstep(recentered_qs, bd).clamp(
            (base_q_nominal - max_dq).max(1),
            (base_q_nominal + max_dq).min(255),
        )
    } else {
        base_q_nominal
    };

    let lo = (new_base - max_dq).max(delta_q_res.max(1));
    let hi = (new_base + max_dq).min(255 - delta_q_res);
    for i in 0..n {
        let shift = if active[i] {
            target_ln_qs[i] - mean_rel + rate_qstep_bias
        } else {
            rate_qstep_bias
        };
        let q_target = qindex_closest_to_ac_qstep(base_qstep * shift.exp(), bd);
        sb_q[i] = q_target.clamp(lo, hi.max(lo));
    }
    new_base
}

pub(super) fn qindex_closest_to_ac_qstep(target_qstep: f64, bd: u8) -> i32 {
    let mut best_q = 1i32;
    let mut best_err = f64::INFINITY;
    for q in 1..=255 {
        let qs = f64::from(av1_ac_quant_qtx(q, 0, bd));
        let err = (qs - target_qstep).abs();
        if err < best_err {
            best_err = err;
            best_q = q;
        }
    }
    best_q
}

// ============================================================================
// Spatial map pooling & YUV -> RGB conversion helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn pool_map_to_grids(
    map: &MapView<'_>,
    w: usize,
    h: usize,
    b16_cols: usize,
    b16_rows: usize,
    b16_out: &mut [f64],
    sb_px: usize,
    sb_cols: usize,
    sb_rows: usize,
    sb_out: &mut [f64],
) -> Result<bool, whereat::At<MetricError>> {
    b16_out.fill(0.0);
    sb_out.fill(0.0);
    let mut b16_w = vec![0.0f64; b16_cols * b16_rows];
    let mut sb_w = vec![0.0f64; sb_cols * sb_rows];

    if map.grid.is_pixel_aligned()
        && map.width() as usize >= w
        && map.height() as usize >= h
        && map.f32_row(0).is_some()
    {
        for py in 0..h {
            let row = map
                .f32_row(py as u32)
                .ok_or_else(|| whereat::at!(MetricError::new(zenpsy_api::ErrorKind::Internal)))?;
            let br = py / 16;
            let sr = py / sb_px;
            for (px, &raw) in row[..w].iter().enumerate() {
                let loss = map.spec.loss(f64::from(raw)).ok_or_else(|| {
                    whereat::at!(MetricError::new(zenpsy_api::ErrorKind::UnsupportedInput))
                })?;
                let bi = br * b16_cols + (px / 16);
                b16_out[bi] += loss;
                b16_w[bi] += 1.0;
                let si = sr * sb_cols + (px / sb_px);
                sb_out[si] += loss;
                sb_w[si] += 1.0;
            }
        }
    } else {
        for cy in 0..map.height() {
            for cx in 0..map.width() {
                let loss = map.loss_at(cx, cy).ok_or_else(|| {
                    whereat::at!(MetricError::new(zenpsy_api::ErrorKind::UnsupportedInput))
                })?;
                let (x0, y0, x1, y1) = map.grid.cell_bounds(cx, cy);
                let cx0 = x0.clamp(0, w as i64) as usize;
                let cy0 = y0.clamp(0, h as i64) as usize;
                let cx1 = x1.clamp(0, w as i64) as usize;
                let cy1 = y1.clamp(0, h as i64) as usize;
                if cx0 >= cx1 || cy0 >= cy1 {
                    continue;
                }
                let area = ((cx1 - cx0) * (cy1 - cy0)) as f64;
                let mx = (cx0 + cx1) / 2;
                let my = (cy0 + cy1) / 2;
                let bi = (my / 16).min(b16_rows - 1) * b16_cols + (mx / 16).min(b16_cols - 1);
                b16_out[bi] += loss * area;
                b16_w[bi] += area;
                let si = (my / sb_px).min(sb_rows - 1) * sb_cols + (mx / sb_px).min(sb_cols - 1);
                sb_out[si] += loss * area;
                sb_w[si] += area;
            }
        }
    }

    for i in 0..b16_out.len() {
        if b16_w[i] > 0.0 {
            b16_out[i] /= b16_w[i];
        }
    }
    for i in 0..sb_out.len() {
        if sb_w[i] > 0.0 {
            sb_out[i] /= sb_w[i];
        }
    }
    Ok(map.spec.scale() == ScoreScale::PerceptualDistance)
}

#[cfg(test)]
mod tests {
    use super::compute_lagrangian_sensitivity;

    #[test]
    fn perceptual_distance_matches_rmse_dimensionally() {
        // Two blocks with identical perceptual masking sensitivity S = 1 but 2x amplitude
        // (4x MSE): m_norm = [0.4, 1.6] with SENSITIVITY_MSE_DELTA = 0.05.
        let mses = [1.0, 4.0];
        let lams = [1.0, 1.0];
        let d_amp = [1.0, 2.0];
        let (sens_pd, _, _) = compute_lagrangian_sensitivity(&d_amp, &mses, &lams, true);
        let expect_pd = (0.4_f64.sqrt() + 0.05) / (0.4_f64.sqrt() + 0.025);
        assert!(
            ((sens_pd[1] / sens_pd[0]) - expect_pd).abs() < 1e-9,
            "PerceptualDistance ratio mismatch: got {}, expected {expect_pd}",
            sens_pd[1] / sens_pd[0]
        );

        let d_energy = [1.0, 4.0];
        let (sens_en, _, _) = compute_lagrangian_sensitivity(&d_energy, &mses, &lams, false);
        let expect_en = (1.6 / 1.65) / (0.4 / 0.45);
        assert!(
            ((sens_en[1] / sens_en[0]) - expect_en).abs() < 1e-9,
            "LinearEnergy ratio mismatch: got {}, expected {expect_en}",
            sens_en[1] / sens_en[0]
        );

        // Contrast: feeding amplitude-scaled d_amp into LinearEnergy drops ratio to ~0.545 (2x off).
        let (sens_mismatch, _, _) = compute_lagrangian_sensitivity(&d_amp, &mses, &lams, false);
        assert!(sens_mismatch[1] / sens_mismatch[0] < 0.6);
    }
}
