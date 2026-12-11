//! Luma reconstruction and statistics for the GOOD lookahead first pass.

use std::sync::Arc;

use aom_dsp::quant::{Dequants, Quants, av1_build_quantizer, set_q_index};
use aom_dsp::recon::{ReconScratch, reconstruct_txb_into};

use super::{
    FirstpassStats, FrameStats, INVALID_ROW, UpdateFirstpassStatsParams, find_fp_qindex, get_bsize,
    get_num_mbs, raw_motion_error_stdev,
};
use crate::inter_frame::RefFrame;
use crate::inter_partition::InterPartitionModel;
use crate::key_frame::KeyFrameConfig;
use crate::tx_search::{BLK_H_B, BLK_W_B};
use crate::{QuantKind, QuantParams, XformQuantScratch, xform_quant_into};

const INTRA_MODE_PENALTY: i64 = 1024;

#[derive(Clone, Default)]
pub(crate) struct LookaheadFirstPass {
    last: Option<Arc<FirstPassPicture>>,
    golden: Option<Arc<FirstPassPicture>>,
    last2: Option<Arc<FirstPassPicture>>,
    last_source: Option<Arc<[u16]>>,
    golden_lag: i32,
    screen: bool,
}

struct FirstPassPicture {
    recon: RefFrame,
    motion: InterPartitionModel,
}

struct TransformBlock<'a> {
    qp: QuantParams<'a>,
    forward: XformQuantScratch,
    inverse: ReconScratch,
}

impl TransformBlock<'_> {
    fn encode(&mut self, residual: &[i16; 16], recon: &mut [u16], stride: usize) {
        let result = xform_quant_into(
            residual,
            0,
            0,
            QuantKind::B,
            &self.qp,
            false,
            &mut self.forward,
        );
        if result.eob > 0 {
            reconstruct_txb_into(
                recon,
                stride,
                0,
                0,
                &self.forward.qcoeff[..16],
                *self.qp.dequant,
                None,
                i32::from(self.qp.bd),
                &mut self.inverse,
            );
        }
    }
}

impl LookaheadFirstPass {
    pub(crate) fn analyze(
        &mut self,
        source: &RefFrame,
        cfg: &KeyFrameConfig,
        duration: i64,
        stop: Option<&dyn how_far::Pulse>,
    ) -> Result<FirstpassStats, enough::StopReason> {
        let (width, height) = (source.width, source.height);
        let (mi_cols, mi_rows) = (width.div_ceil(8) * 2, height.div_ceil(8) * 2);
        let (stride, rows) = (width.next_multiple_of(16), height.next_multiple_of(16));
        let raw: Arc<[u16]> = pad_luma(source, stride, rows).into();
        let screen = if self.last.is_none() {
            crate::screen_detect::estimate_screen_content_standard(
                &raw,
                stride,
                mi_cols * 4,
                mi_rows * 4,
                cfg.bit_depth,
            )
            .is_screen_content_type
        } else {
            self.screen
        };
        let (unit, fp_bsize) = if screen { (8, 3) } else { (16, 6) };
        let num_mbs_16x16 = (stride / 16 * (rows / 16)) as i32;
        let num_units = get_num_mbs(fp_bsize, num_mbs_16x16);
        let (unit_rows, unit_cols) = (rows / unit, stride / unit);
        let mut reconstruct = vec![0; raw.len()];
        let qindex = find_fp_qindex(cfg.bit_depth);
        let mut quants = Quants::zeroed();
        let mut dequants = Dequants::zeroed();
        av1_build_quantizer(
            cfg.bit_depth,
            0,
            0,
            0,
            0,
            0,
            &mut quants,
            &mut dequants,
            cfg.quality.sharpness,
        );
        let rows = set_q_index(&quants, &dequants, qindex as usize, 0);
        let mut transform = TransformBlock {
            qp: QuantParams::from_plane_rows(&rows, QuantKind::B, cfg.bit_depth, false),
            forward: XformQuantScratch::default(),
            inverse: ReconScratch::default(),
        };
        let mut block_stats = vec![
            FrameStats {
                image_data_start_row: INVALID_ROW,
                ..Default::default()
            };
            unit_rows * unit_cols
        ];
        let mut raw_errors = vec![
            0;
            if self.last.is_some() {
                block_stats.len()
            } else {
                0
            }
        ];
        let mut above_mv = (0, 0);
        for row in 0..height.div_ceil(unit) {
            if let Some(stop) = stop {
                stop.check()?;
            }
            let mut center_mv = (0, 0);
            let mut last_nonzero = above_mv;
            for col in 0..width.div_ceil(unit) {
                let bsize = get_bsize(
                    mi_rows as i32,
                    mi_cols as i32,
                    fp_bsize,
                    row as i32,
                    col as i32,
                ) as usize;
                let (y, x) = (row * unit, col * unit);
                let (w, h) = (BLK_W_B[bsize], BLK_H_B[bsize]);
                let offset = y * stride + x;
                let mb = &mut block_stats[row * unit_cols + col];
                let intra_error = intra_reconstruct(
                    &raw,
                    &mut reconstruct,
                    stride,
                    (y, x),
                    (w, h),
                    &mut transform,
                );
                let intra_error = intra_error >> ((cfg.bit_depth - 8) * 2);
                if intra_error < 50 {
                    mb.intra_skip_count = 1;
                } else if col > 0 {
                    mb.image_data_start_row = row as i32;
                }
                let log_intra = (intra_error as f64).ln_1p();
                mb.intra_factor = 1.0 + (10.0 - log_intra).max(0.0) * 0.05;
                let level = i32::from(raw[offset] >> (cfg.bit_depth - 8));
                mb.brightness_factor = if level < 64 && log_intra < 9.0 {
                    1.0 + 0.01 * f64::from(64 - level)
                } else {
                    1.0
                };
                mb.frame_avg_wavelet_energy = -1;
                let intra_error = intra_error + INTRA_MODE_PENALTY;
                mb.intra_error = intra_error;

                if let Some(last) = &self.last {
                    let raw_error = block_error(
                        &raw[offset..],
                        self.last_source.as_ref().map(|s| &s[offset..]).unwrap(),
                        stride,
                        (w, h),
                        cfg.bit_depth,
                    );
                    raw_errors[row * unit_cols + col] = raw_error as i32;
                    let motion = |reference: &FirstPassPicture, center, search| {
                        estimate_motion(
                            reference,
                            &raw[offset..],
                            stride,
                            (y, x),
                            (w, h),
                            center,
                            search,
                            cfg,
                            qindex,
                        )
                    };
                    let (motion_error, mv) = motion(last, center_mv, raw_error > 25);
                    let golden_error = self
                        .golden
                        .as_ref()
                        .filter(|_| source.order_hint > 1)
                        .map(|golden| motion(golden, (0, 0), true).0);
                    if golden_error.is_some_and(|err| err < motion_error && err < intra_error) {
                        mb.second_ref_count = 1;
                    }
                    mb.sr_coded_error =
                        golden_error.map_or(motion_error, |err| err.min(intra_error));
                    if let Some(last2) = self.last2.as_ref().filter(|_| source.order_hint > 2) {
                        mb.lt_coded_error = motion(last2, (0, 0), true).0.min(intra_error);
                    }
                    mb.coded_error = intra_error.min(motion_error);
                    center_mv = (0, 0);
                    if motion_error <= intra_error {
                        if (intra_error - INTRA_MODE_PENALTY) * 9 <= motion_error * 10
                            && intra_error < 2 * INTRA_MODE_PENALTY
                        {
                            mb.neutral_count = 1.0;
                        } else if intra_error > 8192 && intra_error < 3 * motion_error {
                            mb.neutral_count = motion_error as f64
                                / crate::pass2_model::double_divide_check(intra_error as f64);
                        }
                        center_mv = (mv.0 * 8, mv.1 * 8);
                        // firstpass_inter_prediction restores only pre[0].buf to
                        // LAST after the golden search. MC reads pre[0].buf0,
                        // which still points at the golden frame.
                        let recon_reference = self
                            .golden
                            .as_deref()
                            .filter(|_| source.order_hint > 1)
                            .unwrap_or(last);
                        inter_reconstruct(
                            &raw,
                            &mut reconstruct,
                            stride,
                            (y, x),
                            (w, h),
                            recon_reference,
                            mv,
                            &mut transform,
                        );
                        mb.sum_mvr = center_mv.0;
                        mb.sum_mvc = center_mv.1;
                        mb.sum_mvr_abs = center_mv.0.abs();
                        mb.sum_mvc_abs = center_mv.1.abs();
                        mb.sum_mvrs = i64::from(center_mv.0).pow(2);
                        mb.sum_mvcs = i64::from(center_mv.1).pow(2);
                        mb.inter_count = 1;
                        mb.accumulate_mv_stats(
                            (center_mv.0 as i16, center_mv.1 as i16),
                            (mv.0 as i16, mv.1 as i16),
                            row as i32,
                            col as i32,
                            unit_rows as i32,
                            unit_cols as i32,
                            &mut last_nonzero,
                        );
                    }
                    if col == 0 {
                        above_mv = last_nonzero;
                    }
                } else {
                    mb.coded_error = intra_error;
                    mb.sr_coded_error = intra_error;
                    mb.lt_coded_error = intra_error;
                }
            }
        }
        let mut frame = FrameStats::accumulate_frame_stats(&block_stats, unit_rows, unit_cols);
        let mid_row = unit_rows as i32 / 2;
        if frame.image_data_start_row > mid_row || frame.image_data_start_row == INVALID_ROW {
            frame.image_data_start_row = mid_row;
        }
        if frame.image_data_start_row > 0 {
            frame.intra_skip_count =
                (frame.intra_skip_count - frame.image_data_start_row * unit_cols as i32 * 2).max(0);
        }
        frame.intra_factor /= f64::from(num_units);
        frame.brightness_factor /= f64::from(num_units);
        let fps = FirstpassStats::from_frame_stats(
            &frame,
            UpdateFirstpassStatsParams {
                num_mbs_16x16,
                fp_block_size: fp_bsize,
                frame_number: source.order_hint,
                ts_duration: duration,
                raw_err_stdev: raw_motion_error_stdev(&raw_errors),
                width: width as i32,
                height: height as i32,
            },
        );

        let recon = RefFrame::new(
            reconstruct,
            Vec::new(),
            Vec::new(),
            stride,
            0,
            width,
            height,
            0,
            0,
            source.order_hint,
        );
        let motion = InterPartitionModel::new(&recon, cfg.cpu_used, true);
        let picture = Arc::new(FirstPassPicture { recon, motion });
        if self.last.is_none() {
            self.golden = Some(Arc::clone(&picture));
            self.last2 = Some(Arc::clone(&picture));
        } else {
            if fps.pcnt_inter < 0.2 {
                self.last2 = self.golden.clone();
            }
            if self.golden_lag > 3
                || (fps.pcnt_inter > 0.20
                    && fps.intra_error / crate::pass2_model::double_divide_check(fps.coded_error)
                        > 2.0)
            {
                self.golden = self.last.clone();
                self.golden_lag = 0;
            }
        }
        self.golden_lag += 1;
        self.last = Some(picture);
        self.last_source = Some(raw);
        self.screen = screen;
        Ok(fps)
    }
}

fn pad_luma(source: &RefFrame, stride: usize, rows: usize) -> Vec<u16> {
    let mut plane = vec![0; stride * rows];
    for (row, dst) in plane.chunks_exact_mut(stride).enumerate() {
        let start = row.min(source.height - 1) * source.stride;
        let visible = &source.y[start..start + source.width];
        dst[..source.width].copy_from_slice(visible);
        dst[source.width..].fill(visible[source.width - 1]);
    }
    plane
}

fn intra_reconstruct(
    source: &[u16],
    recon: &mut [u16],
    stride: usize,
    (row, col): (usize, usize),
    (w, h): (usize, usize),
    transform: &mut TransformBlock<'_>,
) -> i64 {
    let mut sse = 0;
    for y in (row..row + h).step_by(4) {
        for x in (col..col + w).step_by(4) {
            let offset = y * stride + x;
            let mut sum = 0u32;
            let mut edges = 0;
            if y != 0 {
                sum += recon[offset - stride..offset - stride + 4]
                    .iter()
                    .map(|&v| u32::from(v))
                    .sum::<u32>();
                edges += 4;
            }
            if x != 0 {
                sum += (0..4)
                    .map(|i| u32::from(recon[offset + i * stride - 1]))
                    .sum::<u32>();
                edges += 4;
            }
            let dc = (sum + edges / 2)
                .checked_div(edges)
                .unwrap_or(1u32 << (transform.qp.bd - 1)) as u16;
            let mut residual = [0; 16];
            for (r, line) in residual.chunks_exact_mut(4).enumerate() {
                let start = offset + r * stride;
                recon[start..start + 4].fill(dc);
                for (pixel, &value) in line.iter_mut().zip(&source[start..start + 4]) {
                    *pixel = value as i16 - dc as i16;
                    sse += i64::from(*pixel).pow(2);
                }
            }
            transform.encode(&residual, &mut recon[offset..], stride);
        }
    }
    sse
}

fn inter_reconstruct(
    source: &[u16],
    recon: &mut [u16],
    stride: usize,
    (row, col): (usize, usize),
    (w, h): (usize, usize),
    reference: &FirstPassPicture,
    mv: (i32, i32),
    transform: &mut TransformBlock<'_>,
) {
    let offset = row * stride + col;
    crate::inter_pred_enc::predict_inter_plane(
        &reference.recon,
        0,
        (col, row),
        (w, h),
        (mv.0 * 8, mv.1 * 8),
        (0, 0),
        0,
        transform.qp.bd,
        &mut recon[offset..],
        stride,
    );
    for y in (row..row + h).step_by(4) {
        for x in (col..col + w).step_by(4) {
            let offset = y * stride + x;
            let mut residual = [0; 16];
            for (r, values) in residual.chunks_exact_mut(4).enumerate() {
                let off = offset + r * stride;
                for c in 0..4 {
                    values[c] = source[off + c] as i16 - recon[off + c] as i16;
                }
            }
            transform.encode(&residual, &mut recon[offset..], stride);
        }
    }
}

fn block_error(
    src: &[u16],
    reference: &[u16],
    stride: usize,
    (w, h): (usize, usize),
    bd: u8,
) -> i64 {
    let sse = aom_dsp::dist::highbd_sse(src, stride, reference, stride, w, h);
    let shift = (bd - 8) * 2;
    if shift == 0 {
        sse
    } else {
        (sse + (1 << (shift - 1))) >> shift
    }
}

fn estimate_motion(
    reference: &FirstPassPicture,
    src: &[u16],
    stride: usize,
    (row, col): (usize, usize),
    dims: (usize, usize),
    center: (i32, i32),
    search: bool,
    cfg: &KeyFrameConfig,
    qindex: i32,
) -> (i64, (i32, i32)) {
    let ref_offset = row * reference.recon.stride + col;
    let mut best = (
        block_error(
            src,
            &reference.recon.y[ref_offset..],
            stride,
            dims,
            cfg.bit_depth,
        ),
        (0, 0),
    );
    if search {
        for (index, start) in [center, (0, 0)].into_iter().enumerate() {
            if index > 0 && center == (0, 0) {
                break;
            }
            let candidate = reference.motion.firstpass_motion_search(
                src,
                stride,
                (row, col),
                dims,
                start,
                cfg.bit_depth,
                qindex,
            );
            if candidate.0 < best.0 {
                best = candidate;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temporal_filter::test_translation;

    fn configuration() -> KeyFrameConfig {
        let mut cfg = KeyFrameConfig::allintra_speed0(720, 720, 10, false, 1, 1, 42);
        cfg.cpu_used = 3;
        cfg.sb_size_128 = true;
        cfg
    }

    fn hash_luma(picture: &FirstPassPicture) -> u64 {
        picture
            .recon
            .y
            .iter()
            .fold(14_695_981_039_346_656_037u64, |hash, &value| {
                (hash ^ u64::from(value)).wrapping_mul(1_099_511_628_211)
            })
    }

    #[test]
    fn good_lookahead_firstpass_matches_libaom() {
        let expected = [
            (
                0xc53d_eec8_9d9f_7625,
                [
                    0x40395f92c5f92c60,
                    0x40395f92c5f92c60,
                    0x40395f92c5f92c60,
                    0x40395f92c5f92c60,
                ],
            ),
            (
                0x513c_7e2e_5e9a_8e45,
                [
                    0x4039476d5a63df22,
                    0x4022256b954d3e12,
                    0x4022256b954d3e12,
                    0x4021c71c71c71c72,
                ],
            ),
            (
                0xe54b_379f_096a_e5e5,
                [
                    0x403951aacb07b62c,
                    0x40224c5b8724890a,
                    0x40224c5b8724890a,
                    0x4021c71c71c71c72,
                ],
            ),
            (
                0x3eed_2ff6_8974_d185,
                [
                    0x40393a2730abee4d,
                    0x40222730abee4d1e,
                    0x40222bfe7ba375f3,
                    0x40222c3f35ba7819,
                ],
            ),
            (
                0x3829_1211_80b2_b4c5,
                [
                    0x4039487042bfe7ba,
                    0x40224e209dc59815,
                    0x402257fcf746ebe6,
                    0x40225dcdaf581d54,
                ],
            ),
        ];
        let cfg = configuration();
        let mut pass = LookaheadFirstPass::default();
        for (index, (hash, errors)) in expected.into_iter().enumerate() {
            let source = test_translation(index as i32, true);
            let stats = pass
                .analyze(&source, &cfg, 333333 + i64::from(index == 2), None)
                .unwrap();
            let actual_hash = hash_luma(pass.last.as_ref().unwrap());
            let actual_errors = [
                stats.intra_error,
                stats.coded_error,
                stats.sr_coded_error,
                stats.lt_coded_error,
            ]
            .map(f64::to_bits);
            assert_eq!(
                (actual_hash, actual_errors),
                (hash, errors),
                "frame {index}, {stats:?}"
            );
        }
    }

    #[test]
    fn good_lookahead_firstpass_motion_matches_libaom() {
        let expected = [
            (0xb0865e83824e7eb4, 0x4091f213f96d19aa, 0, 0, 0),
            (
                0xd27593d1b21c4b49,
                0x4017518a6dfc3519,
                0x3ff0000000000000,
                0,
                0x41218d84cdecdf2a,
            ),
            (
                0xb5f583b9a2e3796a,
                0x40173cced29d84de,
                0x3ff0000000000000,
                0x3f8f5a23250a7e2b,
                0x4121cd2faf5657cc,
            ),
            (
                0x4e64fa532275c6e6,
                0x40172ea61d950c84,
                0x3fef49f49f49f49f,
                0x3fb0d056fa0eeae3,
                0x412235429cfaba83,
            ),
            (
                0x3fbe05ebe8deb57d,
                0x4017312d627b2202,
                0x3fef49f49f49f49f,
                0x3fb1316e1c922428,
                0x41226dae0e34aeb9,
            ),
        ];
        let cfg = configuration();
        let mut pass = LookaheadFirstPass::default();
        for (order, reference) in expected.into_iter().enumerate() {
            let source = test_translation(order as i32, false);
            let stats = pass
                .analyze(&source, &cfg, 333333 + i64::from(order == 2), None)
                .unwrap();
            assert_eq!(
                (
                    hash_luma(pass.last.as_ref().unwrap()),
                    stats.coded_error.to_bits(),
                    stats.pcnt_motion.to_bits(),
                    stats.pcnt_second_ref.to_bits(),
                    stats.raw_error_stdev.to_bits(),
                ),
                reference,
                "frame {order}"
            );
        }
    }
}
