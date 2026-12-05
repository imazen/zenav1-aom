//! GOOD inter partition prediction from the luma source and reference.
//! See `av1_predict_max_partition` and `av1_simple_motion_search_early_term_none`
//! in libaom's `av1/encoder/partition_strategy.c`.

use std::collections::HashMap;

use aom_dsp::entropy::default_cdfs::{DEFAULT_NMV_COMPS, DEFAULT_NMV_JOINTS};
use aom_dsp::quant::av1_dc_quant_qtx;

use crate::cnn_partition::nn::{nn_predict_dispatched, softmax};
use crate::encode_sb::SbEncodeEnv;
use crate::inter_frame::RefFrame;
use crate::inter_me::{SingleMotionSearchParams, good_motion_mv, good_motion_search};
use crate::inter_partition_weights as weights;
use crate::intrabc_search::{
    DvCosts, FullMvLimits, MV_SUBPEL_HIGH, MV_SUBPEL_LOW, SiteCfg, fill_nmv_costs,
    get_fullmv_from_mv, simple_motion_search_sse,
};
use crate::partition::PartRdStats;
use crate::partition_pick::perpixel_variance_y;
use crate::rd::{av1_set_error_per_bit, av1_set_sad_per_bit};
use crate::tx_search::{BLK_H_B, BLK_W_B, MI_SIZE_HIGH_B, MI_SIZE_WIDE_B};

const BLOCK: usize = 16;
const SB: usize = 128;
const SB_BSIZE: usize = 15;
const INTERP_MARGIN: usize = 8;
const REF_MARGIN: usize = SB + 32;
const MAX_FULL_PEL: i32 = 1023;

/// Reference luma with edge replication and frame-level motion search costs.
pub struct InterPartitionModel {
    reference: Vec<u16>,
    stride: usize,
    width: usize,
    height: usize,
    width_mi_aligned: usize,
    height_mi_aligned: usize,
    mv_costs: DvCosts,
    speed: i32,
    step_param: usize,
}

impl InterPartitionModel {
    pub(crate) fn firstpass_motion_search(
        &self,
        src: &[u16],
        stride: usize,
        (row, col): (usize, usize),
        (w, h): (usize, usize),
        center: (i32, i32),
        bit_depth: u8,
        qindex: i32,
    ) -> (i64, (i32, i32)) {
        let (row_min, row_max) = mv_limits(row as i32, h, self.height_mi_aligned);
        let (col_min, col_max) = mv_limits(col as i32, w, self.width_mi_aligned);
        let rdmult = crate::rd::av1_compute_rd_mult_based_on_qindex(
            bit_depth,
            // The lookahead stage uses the initial GF entry for all input.
            crate::rd::FrameUpdateType::Kf,
            qindex,
            crate::rd::TuneMetric::Psnr,
            crate::rd::EncMode::Good,
        );
        let error_per_bit = av1_set_error_per_bit(rdmult);
        let params = SingleMotionSearchParams {
            src,
            src_off: 0,
            src_stride: stride,
            refb: &self.reference,
            ref_origin: (row + REF_MARGIN) * self.stride + col + REF_MARGIN,
            ref_stride: self.stride,
            w,
            h,
            ref_mv: center,
            dv: &self.mv_costs,
            error_per_bit,
            sad_per_bit: av1_set_sad_per_bit(qindex, bit_depth),
            mv_limits: FullMvLimits {
                row_min,
                row_max,
                col_min,
                col_max,
            },
            step_param: 3 + crate::firstpass::get_search_range(
                self.width as i32,
                self.height as i32,
            ) as usize,
            allow_hp: true,
            force_integer_mv: false,
            forced_stop: 0,
            iters_per_step: 1,
        };
        let (mv, (_, sse), _) = crate::intrabc_search::good_fullpel_motion_search(
            &params,
            (get_fullmv_from_mv(center.0), get_fullmv_from_mv(center.1)),
            bit_depth,
            false,
            SiteCfg::FirstPass,
            self.speed,
            i64::MAX,
            &mut None,
        );
        let mv_cost = crate::intrabc_search::mv_err_cost(
            mv.0 - center.0,
            mv.1 - center.1,
            &self.mv_costs,
            error_per_bit,
        );
        (
            i64::from(sse) + i64::from(mv_cost) + 32,
            (mv.0 / 8, mv.1 / 8),
        )
    }

    pub(crate) fn allocation_bytes(width: u64, height: u64) -> u64 {
        (width.next_multiple_of(8) + 2 * REF_MARGIN as u64)
            * (height.next_multiple_of(8) + 2 * REF_MARGIN as u64)
            * size_of::<u16>() as u64
    }

    pub(crate) fn new(reference: &RefFrame, speed: i32, high_precision_mv: bool) -> Self {
        let width = reference.width;
        let height = reference.height;
        let width_mi_aligned = width.next_multiple_of(8);
        let height_mi_aligned = height.next_multiple_of(8);
        let stride = width_mi_aligned + 2 * REF_MARGIN;
        let mut padded = vec![0; stride * (height_mi_aligned + 2 * REF_MARGIN)];
        for (row, dest) in padded.chunks_exact_mut(stride).enumerate() {
            let src_row = row.saturating_sub(REF_MARGIN).min(height - 1);
            let start = src_row * reference.stride;
            let pixels = &reference.y[start..start + width];
            dest[..REF_MARGIN].fill(pixels[0]);
            dest[REF_MARGIN..REF_MARGIN + width].copy_from_slice(pixels);
            dest[REF_MARGIN + width..].fill(pixels[width - 1]);
        }
        let precision = if high_precision_mv {
            MV_SUBPEL_HIGH
        } else {
            MV_SUBPEL_LOW
        };
        let mv_costs = fill_nmv_costs(
            precision,
            &DEFAULT_NMV_JOINTS,
            &DEFAULT_NMV_COMPS[0],
            &DEFAULT_NMV_COMPS[1],
        );
        let step_param = motion_search_step(width.max(height));
        Self {
            reference: padded,
            stride,
            width,
            height,
            width_mi_aligned,
            height_mi_aligned,
            mv_costs,
            speed,
            step_param,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_mv(
        &self,
        a: &crate::inter_rd::InterLeafArgs<'_>,
        ref_mv: (i32, i32),
        search_range: Option<i32>,
        mv_costs: &DvCosts,
        allow_hp: bool,
        force_integer_mv: bool,
        keep_fullpel: Option<impl FnOnce((i32, i32), i32) -> bool>,
    ) -> Option<((i32, i32), i32, u32)> {
        let row = a.mi_row * 4;
        let col = a.mi_col * 4;
        let w = crate::tx_search::BLK_W_B[a.bsize];
        let h = crate::tx_search::BLK_H_B[a.bsize];
        let max_mv = [a.nearest_mv.0, a.nearest_mv.1, a.near_mv.0, a.near_mv.1]
            .into_iter()
            .map(i32::unsigned_abs)
            .max()
            .unwrap_or(0) as usize
            >> 3;
        let tx = a.transform_search.as_ref();
        let method = self.search_method(a.qindex);
        let mut step_param = (motion_search_step(max_mv) + self.step_param) / 2;
        if let Some(range) = search_range {
            // motion_search_facade caps the initial diamond radius at twice
            // the range. A zero range skips all diamond steps.
            let radii = method.radii();
            let steps = radii.partition_point(|&radius| radius <= 2 * range);
            step_param = step_param.max(radii.len() - steps);
        }
        let p = SingleMotionSearchParams {
            src: a.src_y,
            src_off: a.off_y,
            src_stride: a.stride,
            refb: &self.reference,
            ref_origin: (row as usize + REF_MARGIN) * self.stride + col as usize + REF_MARGIN,
            ref_stride: self.stride,
            w,
            h,
            ref_mv,
            dv: mv_costs,
            error_per_bit: av1_set_error_per_bit(a.rdmult),
            sad_per_bit: av1_set_sad_per_bit(a.qindex, a.bd),
            mv_limits: self.block_mv_limits(a),
            step_param,
            allow_hp,
            force_integer_mv,
            forced_stop: 0,
            iters_per_step: if self.speed == 1 { 2 } else { 1 },
        };
        let tpl_start = tx.and_then(|search| search.tpl).and_then(|(tpl, index)| {
            use crate::intrabc_search::get_fullmv_from_mv;
            tpl.motion_search_start(
                index,
                (a.mi_row, a.mi_col),
                a.bsize,
                (a.ref_frame_id - 1) as usize,
                (get_fullmv_from_mv(ref_mv.0), get_fullmv_from_mv(ref_mv.1)),
            )
        });
        let second_mv_level = if self.speed == 1 {
            0
        } else if self.width.min(self.height) < 720 {
            1
        } else if tx.is_some_and(|search| search.boosted()) {
            0
        } else {
            2
        };
        let (mut best, second) = good_motion_search(
            &p,
            tpl_start,
            a.bd,
            h >= 16 && self.width.min(self.height) >= 720,
            method,
            self.speed,
            second_mv_level < 2,
            |mv| keep_fullpel.is_none_or(|keep| keep(mv, p.mv_rate(mv))),
        )?;
        if let Some(second) = second
            && second.best_mv != best.best_mv
        {
            let second_wins = if second_mv_level == 0 {
                let rate = |mv| p.mv_rate(mv);
                tx.is_some_and(|search| {
                    search.estimate_motion_tx_rd(a, second.best_mv, rate(second.best_mv))
                        < search.estimate_motion_tx_rd(a, best.best_mv, rate(best.best_mv))
                })
            } else {
                second.besterr < best.besterr
            };
            if second_wins {
                best = second;
            }
        }
        Some((best.best_mv, p.mv_rate(best.best_mv), best.sse))
    }

    pub(crate) fn block_mv_limits(&self, a: &crate::inter_rd::InterLeafArgs<'_>) -> FullMvLimits {
        let (row_min, row_max) = mv_limits(a.mi_row * 4, BLK_H_B[a.bsize], self.height_mi_aligned);
        let (col_min, col_max) = mv_limits(a.mi_col * 4, BLK_W_B[a.bsize], self.width_mi_aligned);
        FullMvLimits {
            row_min,
            row_max,
            col_min,
            col_max,
        }
    }

    /// Minimum full-pixel SAD of the first two reference MVs (`av1_mv_pred`).
    pub(crate) fn reference_sad(
        &self,
        env: &crate::encode_sb::SbEncodeEnv<'_>,
        (mi_row, mi_col): (i32, i32),
        bsize: usize,
        mvs: &aom_dsp::entropy::dv_ref::InterMvRefs,
    ) -> u32 {
        use crate::intrabc_search::{get_fullmv_from_mv, sad_wxh};
        let (row, col) = (mi_row * 4, mi_col * 4);
        let (w, h) = (BLK_W_B[bsize], BLK_H_B[bsize]);
        let origin = (row as usize + REF_MARGIN) * self.stride + col as usize + REF_MARGIN;
        let clamp = |mv, pos: i32, extent, block| {
            let mv = get_fullmv_from_mv(mv);
            mv.clamp(-pos - block - 4, extent - pos + 4)
        };
        let candidate = |index| {
            if index < usize::from(mvs.ref_mv_count) {
                mvs.stack[index]
            } else {
                mvs.global_mv
            }
        };
        let sad = |(y, x)| {
            let y = clamp(y, row, self.height_mi_aligned as i32, h as i32);
            let x = clamp(x, col, self.width_mi_aligned as i32, w as i32);
            let offset = origin as isize + y as isize * self.stride as isize + x as isize;
            sad_wxh(
                env.src_y,
                env.y_off(mi_row, mi_col),
                env.stride,
                &self.reference,
                offset as usize,
                self.stride,
                w,
                h,
            ) >> (env.bd - 8)
        };
        let first = candidate(0);
        let second = candidate(1);
        if first == second {
            sad(first)
        } else {
            sad(first).min(sad(second))
        }
    }

    pub(crate) fn compound_mv(
        &self,
        a: &crate::inter_rd::InterLeafArgs<'_>,
        motion: &crate::inter_rd::InterMotionSearch<'_>,
        start: (i32, i32),
        ref_mv: (i32, i32),
        second_pred: &[u16],
        joint: bool,
    ) -> ((i32, i32), u32) {
        use crate::intrabc_search::{MV_SUBPEL_HIGH, MV_SUBPEL_NONE};
        let row = a.mi_row as usize * 4;
        let col = a.mi_col as usize * 4;
        crate::inter_me::compound_motion_search(
            &SingleMotionSearchParams {
                src: a.src_y,
                src_off: a.off_y,
                src_stride: a.stride,
                refb: &self.reference,
                ref_origin: (row + REF_MARGIN) * self.stride + col + REF_MARGIN,
                ref_stride: self.stride,
                w: BLK_W_B[a.bsize],
                h: BLK_H_B[a.bsize],
                ref_mv,
                dv: motion.costs,
                error_per_bit: av1_set_error_per_bit(a.rdmult),
                sad_per_bit: av1_set_sad_per_bit(a.qindex, a.bd),
                mv_limits: self.block_mv_limits(a),
                step_param: 5,
                allow_hp: motion.precision == MV_SUBPEL_HIGH,
                force_integer_mv: motion.precision == MV_SUBPEL_NONE,
                forced_stop: 0,
                iters_per_step: if self.speed == 1 { 2 } else { 1 },
            },
            start,
            a.bd,
            self.speed,
            self.search_method(a.qindex),
            second_pred,
            joint,
        )
    }

    fn tpl_mv_limits(&self, (y, x): (usize, usize)) -> FullMvLimits {
        const SIZE: i32 = 16;
        const BORDER: i32 = 32;
        let limits = |pos: usize, extent: usize| {
            let pos = pos as i32;
            let remaining = extent as i32 - pos;
            let ext = INTERP_MARGIN as i32;
            (
                -(pos + BORDER - ext).min(pos + SIZE + ext),
                (remaining - SIZE + BORDER - ext).min(remaining + ext),
            )
        };
        let (row_min, row_max) = limits(y, self.height_mi_aligned);
        let (col_min, col_max) = limits(x, self.width_mi_aligned);
        FullMvLimits {
            row_min,
            row_max,
            col_min,
            col_max,
        }
    }

    pub(crate) fn tpl_starting_sad(
        &self,
        src: &[u16],
        src_stride: usize,
        (y, x): (usize, usize),
        (row, col): (i32, i32),
    ) -> u32 {
        let limits = self.tpl_mv_limits((y, x));
        let row = (y + REF_MARGIN)
            .saturating_add_signed(row.clamp(limits.row_min, limits.row_max) as isize);
        let col = (x + REF_MARGIN)
            .saturating_add_signed(col.clamp(limits.col_min, limits.col_max) as isize);
        aom_dsp::dist::highbd_sad(
            &src[y * src_stride + x..],
            src_stride,
            &self.reference[row * self.stride + col..],
            self.stride,
            16,
            16,
        )
    }

    /// TPL motion search uses a 32-pixel border and a separate speed preset.
    pub(crate) fn tpl_mv(
        &self,
        src: &[u16],
        src_stride: usize,
        pos: (usize, usize),
        center: (i32, i32),
        motion_costs: &DvCosts,
        config: &crate::tpl_model::TplAnalysisConfig,
    ) -> crate::inter_me::SubpelResult {
        let p = self.tpl_motion_params(src, src_stride, pos, center, motion_costs, config);
        crate::inter_me::tpl_motion_search(
            &p,
            config.bit_depth,
            config.skip_sad_rows,
            config.search_method,
            self.speed,
            config.mesh_threshold,
        )
    }

    pub(crate) fn tpl_compound_mv(
        &self,
        src: &[u16],
        src_stride: usize,
        pos: (usize, usize),
        start: (i32, i32),
        reference_mv: (i32, i32),
        motion_costs: &DvCosts,
        config: &crate::tpl_model::TplAnalysisConfig,
        second_pred: &[u16],
    ) -> ((i32, i32), u32) {
        let mut p =
            self.tpl_motion_params(src, src_stride, pos, reference_mv, motion_costs, config);
        // TPL's joint search prices full-pixel motion using the initial
        // single-reference vector. Its fractional refinement uses variance.
        p.error_per_bit = 0;
        crate::inter_me::compound_motion_search(
            &p,
            start,
            config.bit_depth,
            self.speed,
            config.search_method,
            second_pred,
            true,
        )
    }

    fn tpl_motion_params<'a>(
        &'a self,
        src: &'a [u16],
        src_stride: usize,
        (y, x): (usize, usize),
        center: (i32, i32),
        motion_costs: &'a DvCosts,
        config: &crate::tpl_model::TplAnalysisConfig,
    ) -> SingleMotionSearchParams<'a> {
        const SIZE: usize = 16;
        SingleMotionSearchParams {
            src,
            src_off: y * src_stride + x,
            src_stride,
            refb: &self.reference,
            ref_origin: (y + REF_MARGIN) * self.stride + x + REF_MARGIN,
            ref_stride: self.stride,
            w: SIZE,
            h: SIZE,
            ref_mv: center,
            dv: motion_costs,
            error_per_bit: av1_set_error_per_bit(config.rdmult),
            sad_per_bit: av1_set_sad_per_bit(config.qindex, config.bit_depth),
            mv_limits: self.tpl_mv_limits((y, x)),
            step_param: config.reduce_first_step_size,
            allow_hp: config.allow_high_precision_mv,
            force_integer_mv: false,
            forced_stop: i32::from(self.speed >= 3),
            iters_per_step: if self.speed <= 1 { 2 } else { 1 },
        }
    }

    pub(crate) fn temporal_filter_mv(
        &self,
        src: &[u16],
        src_stride: usize,
        (y, x): (usize, usize),
        size: usize,
        start: (i32, i32),
        cfg: crate::temporal_filter::FilterMotionConfig,
    ) -> crate::inter_me::SubpelResult {
        let limits = |pos: usize, extent: usize, crop: usize| {
            let pos = pos as i32;
            let size = size as i32;
            let interp = INTERP_MARGIN as i32;
            let remaining = extent as i32 - pos;
            let min = -(pos + cfg.border - interp).min(pos + size + interp);
            let max = (remaining - size + cfg.border - interp).min(remaining + interp);
            if cfg.sharpness == 3 {
                let lower = -pos - 8;
                let upper = (crop as i32 - pos - size + 8).max(lower);
                (min.max(lower), max.min(upper))
            } else {
                (min, max)
            }
        };
        let (row_min, row_max) = limits(y, self.height_mi_aligned, self.height);
        let (col_min, col_max) = limits(x, self.width_mi_aligned, self.width);
        let p = SingleMotionSearchParams {
            src,
            src_off: y * src_stride + x,
            src_stride,
            refb: &self.reference,
            ref_origin: (y + REF_MARGIN) * self.stride + x + REF_MARGIN,
            ref_stride: self.stride,
            w: size,
            h: size,
            ref_mv: (0, 0),
            dv: &self.mv_costs,
            error_per_bit: 0,
            sad_per_bit: 0,
            mv_limits: FullMvLimits {
                row_min,
                row_max,
                col_min,
                col_max,
            },
            step_param: self.step_param,
            allow_hp: true,
            force_integer_mv: false,
            forced_stop: 0,
            iters_per_step: if self.speed == 1 { 2 } else { 1 },
        };
        let short_edge = self.width.min(self.height);
        let (sad_lambda, sse_lambda) = match short_edge {
            720.. => (8, 1),
            480..=719 => (15, 0),
            _ => (32, 2),
        };
        let full_start = (get_fullmv_from_mv(start.0), get_fullmv_from_mv(start.1));
        let (mv, stats) = crate::intrabc_search::temporal_filter_fullpel_search(
            &p,
            full_start,
            cfg.bit_depth,
            short_edge >= 720,
            self.speed,
            (sad_lambda, sse_lambda),
            (self.speed >= 3 && cfg.q_factor > 20).then_some(2),
        );
        crate::inter_me::temporal_filter_subpel_search(&p, mv, stats, cfg.bit_depth, self.speed)
    }

    /// The OBMC branch of `av1_single_motion_search` starts from the
    /// translational search winner and scores against the weighted target.
    pub(crate) fn obmc_mv(
        &self,
        a: &crate::inter_rd::InterLeafArgs<'_>,
        motion: &crate::inter_rd::InterMotionSearch<'_>,
        mv: (i32, i32),
        reference_mv: (i32, i32),
        (wsrc, mask): (&[i32], &[i32]),
    ) -> ((i32, i32), i32) {
        use crate::inter_fullpel::{
            ObmcFullPelParams, ObmcSubpelParams, ObmcSubpelSearchType,
            find_best_obmc_sub_pixel_tree_up, obmc_full_pixel_search,
        };
        use crate::intrabc_search::{MV_SUBPEL_NONE, get_fullmv_from_mv, set_mv_search_range};
        let (w, h) = (BLK_W_B[a.bsize], BLK_H_B[a.bsize]);
        let ref_origin =
            (a.mi_row as usize * 4 + REF_MARGIN) * self.stride + a.mi_col as usize * 4 + REF_MARGIN;
        let error_per_bit = av1_set_error_per_bit(a.rdmult);
        let block_limits = self.block_mv_limits(a);
        let mut limits = block_limits;
        set_mv_search_range(&mut limits, reference_mv.0, reference_mv.1);
        let fullpel = |(row, col)| (get_fullmv_from_mv(row), get_fullmv_from_mv(col));
        let (error, (row, col)) = obmc_full_pixel_search(
            &ObmcFullPelParams {
                bit_depth: a.bd,
                refb: &self.reference,
                ref_origin,
                ref_stride: self.stride,
                w,
                h,
                wsrc,
                obmc_mask: mask,
                limits,
                dv: motion.costs,
                full_ref_mv: fullpel(reference_mv),
                sad_per_bit: av1_set_sad_per_bit(a.qindex, a.bd),
                error_per_bit,
            },
            fullpel(mv),
            self.step_param,
            self.speed > 0,
        );
        let mut mv = (row * 8, col * 8);
        if error < i32::MAX && motion.precision != MV_SUBPEL_NONE {
            mv = find_best_obmc_sub_pixel_tree_up(&ObmcSubpelParams {
                bit_depth: a.bd,
                filters: &aom_dsp::convolve::SUB_PEL_FILTERS_4,
                refb: &self.reference,
                ref_origin,
                ref_stride: self.stride,
                w,
                h,
                wsrc,
                obmc_mask: mask,
                start_mv: mv,
                ref_mv: reference_mv,
                dv: motion.costs,
                error_per_bit,
                allow_hp: motion.precision == MV_SUBPEL_HIGH,
                forced_stop: 0,
                iters_per_step: if self.speed == 1 { 2 } else { 1 },
                limits: crate::inter_me::subpel_mv_search_range(block_limits, reference_mv),
                search_type: ObmcSubpelSearchType::Upsampled,
            })
            .best_mv;
        }
        let rate = crate::inter_me::mv_bit_cost(
            mv,
            reference_mv,
            &motion.costs.joint_mv,
            &motion.costs.dv_costs[0],
            &motion.costs.dv_costs[1],
            crate::inter_me::MV_COST_WEIGHT,
        );
        (mv, rate)
    }

    // `adjust_speed_features_framesize_qindex_dependent`, evaluated at the
    // frame base qindex. The 16×16 probes are below the threshold for the
    // GOOD block-size-dependent search-method substitution at these speeds.
    fn search_method(&self, qindex: i32) -> SiteCfg {
        let hd = self.width.min(self.height) >= 720;
        match (self.speed, hd, qindex) {
            (3, _, _) | (2, true, 201..) => SiteCfg::Diamond,
            (_, true, _) | (2, false, 41..=170) | (1, false, 51..=170) => SiteCfg::Nstep8Pt,
            (_, false, 171..) => SiteCfg::ClampedDiamond,
            _ => SiteCfg::Nstep,
        }
    }

    /// The maximum square block index for a full superblock, or `None` at a
    /// frame edge where libaom does not run the predictor.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict(
        &self,
        src: &[u16],
        src_stride: usize,
        row: usize,
        col: usize,
        qindex: i32,
        rdmult: i32,
        bit_depth: u8,
        mv_costs: Option<&DvCosts>,
    ) -> Option<usize> {
        if row + SB > self.height_mi_aligned || col + SB > self.width_mi_aligned {
            return None;
        }
        let hd = self.width.min(self.height) >= 720;
        let method = self.search_method(qindex);
        let trace = aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part)
            == Some(((row / 4) as i32, (col / 4) as i32));
        let error_per_bit = av1_set_error_per_bit(rdmult);
        let sad_per_bit = av1_set_sad_per_bit(qindex, bit_depth);
        let mut mv_col = MotionStats::new();
        let mut mv_row = MotionStats::new();
        let mut log_sse = MotionStats::new();
        for y in (row..row + SB).step_by(BLOCK) {
            let (row_min, row_max) = mv_limits(y as i32, BLOCK, self.height_mi_aligned);
            for x in (col..col + SB).step_by(BLOCK) {
                let (col_min, col_max) = mv_limits(x as i32, BLOCK, self.width_mi_aligned);
                let (dy, dx, sse) = simple_motion_search_sse(
                    &src[y * src_stride + x..],
                    src_stride,
                    &self.reference,
                    (y + REF_MARGIN) * self.stride + x + REF_MARGIN,
                    self.stride,
                    bit_depth,
                    mv_costs.unwrap_or(&self.mv_costs),
                    error_per_bit,
                    sad_per_bit,
                    FullMvLimits {
                        row_min: row_min.max(-MAX_FULL_PEL),
                        row_max: row_max.min(MAX_FULL_PEL),
                        col_min: col_min.max(-MAX_FULL_PEL),
                        col_max: col_max.min(MAX_FULL_PEL),
                    },
                    self.step_param,
                    method,
                    self.speed,
                    hd,
                );
                mv_row.add(dy as f32);
                mv_col.add(dx as f32);
                log_sse.add((sse as f32).ln_1p());
            }
        }
        let dc_q = i32::from(av1_dc_quant_qtx(qindex, 0, bit_depth)) >> (bit_depth - 8);
        let features = [
            log_sse.mean(),
            mv_col.mean(),
            mv_row.mean(),
            ((dc_q * dc_q) as f32 / 256.0).ln_1p(),
            mv_col.max_abs,
            mv_row.max_abs,
            log_sse.max_abs,
            mv_col.min_abs,
            mv_row.min_abs,
            log_sse.min_abs,
            log_sse.variance(),
            mv_col.variance(),
            mv_row.variance(),
        ];
        let mut scores = [0.0; 4];
        nn_predict_dispatched(
            &features,
            &[48],
            &[&weights::LAYER_0_KERNEL, &weights::LOGITS_KERNEL],
            &[&weights::LAYER_0_BIAS, &weights::LOGITS_BIAS],
            4,
            true,
            &mut scores,
        );
        let short_edge = self.width.min(self.height);
        let class = if short_edge < 480 {
            let mut best = 0;
            for candidate in 1..scores.len() {
                if scores[candidate] > scores[best] {
                    best = candidate;
                }
            }
            best
        } else {
            let threshold = if short_edge >= 720 {
                // The source pointer in `x` is left at the last 16×16
                // probe. ADAPT_PRED reads 128×128 variance from that origin.
                let variance = self.source_variance(
                    src,
                    src_stride,
                    row + SB - BLOCK,
                    col + SB - BLOCK,
                    bit_depth,
                );
                if trace {
                    aom_dsp::trace_out!(
                        "[sms-max] features={features:?} scores={scores:?} variance={variance}"
                    );
                }
                if variance <= 16 {
                    return Some(SB_BSIZE);
                }
                if variance < 128 { 0.05 } else { 0.1 }
            } else {
                0.2
            };
            let mut cumulative = 0.0;
            softmax(scores)
                .iter()
                .enumerate()
                .rev()
                .find_map(|(i, p)| {
                    cumulative += *p;
                    (f64::from(cumulative) > threshold).then_some(i)
                })
                .expect("the four probabilities sum to one")
        };
        Some((class + 2) * 3)
    }

    fn source_variance(&self, src: &[u16], stride: usize, row: usize, col: usize, bd: u8) -> u32 {
        if col + SB <= stride && row + SB <= src.len() / stride {
            return perpixel_variance_y(src, row * stride + col, stride, SB_BSIZE, bd);
        }
        let mut block = [0; SB * SB];
        for y in 0..SB {
            let start = (row + y).min(self.height - 1) * stride;
            for x in 0..SB {
                block[y * SB + x] = src[start + (col + x).min(self.width - 1)];
            }
        }
        perpixel_variance_y(&block, 0, SB, SB_BSIZE, bd)
    }
}

/// `av1_set_mv_limits` with the GOOD 128×128 encoder border.
fn mv_limits(pos: i32, block: usize, extent: usize) -> (i32, i32) {
    let interp = INTERP_MARGIN as i32;
    let border = REF_MARGIN as i32;
    let block = block as i32;
    let remaining = extent as i32 - pos;
    (
        -(pos + border - interp).min(pos + block + interp),
        (remaining - block + border - interp).min(remaining + interp),
    )
}

/// `av1_init_search_range`, used for the frame size and the largest reference MV.
fn motion_search_step(size: usize) -> usize {
    let mut step = 0;
    while (size.max(16) << step) < MAX_FULL_PEL as usize {
        step += 1;
    }
    step
}

/// The frame and superblock snapshot used by `av1_simple_motion_search_sse_var`.
pub(crate) struct SimpleMotionFrame<'a> {
    pub model: &'a InterPartitionModel,
    pub env: &'a SbEncodeEnv<'a>,
    pub mv_costs: &'a DvCosts,
    pub error_per_bit: i32,
    pub qindex: i32,
    pub allow_hp: bool,
    pub force_integer_mv: bool,
    pub screen_content_tools: bool,
    pub boosted: bool,
}

type MotionBlock = (i32, i32, usize);

#[derive(Clone, Copy)]
struct MotionSample {
    fullpel_mv: (i32, i32),
    sse: u32,
    variance: u32,
}

impl MotionSample {
    fn features(self) -> [f32; 2] {
        [(self.sse as f32).ln_1p(), (self.variance as f32).ln_1p()]
    }
}

impl SimpleMotionFrame<'_> {
    fn probe(&self, (mi_row, mi_col, bsize): MotionBlock, start: (i32, i32)) -> MotionSample {
        let env = self.env;
        if mi_row >= env.mi_rows || mi_col >= env.mi_cols {
            return MotionSample {
                fullpel_mv: start,
                sse: 0,
                variance: 0,
            };
        }
        let luma = env
            .ref_frame
            .and_then(|refs| refs.iter().flatten().next().copied())
            .expect("simple motion search needs an active reference");
        let model = self.model;
        let (row, col) = (mi_row * 4, mi_col * 4);
        let (w, h) = (BLK_W_B[bsize], BLK_H_B[bsize]);
        let (row_min, row_max) = mv_limits(row, h, model.height_mi_aligned);
        let (col_min, col_max) = mv_limits(col, w, model.width_mi_aligned);
        let src_off = env.y_off(mi_row, mi_col);
        let p = SingleMotionSearchParams {
            src: env.src_y,
            src_off,
            src_stride: env.stride,
            refb: &model.reference,
            ref_origin: (row as usize + REF_MARGIN) * model.stride + col as usize + REF_MARGIN,
            ref_stride: model.stride,
            w,
            h,
            ref_mv: (0, 0),
            dv: self.mv_costs,
            error_per_bit: self.error_per_bit,
            sad_per_bit: av1_set_sad_per_bit(self.qindex, env.bd),
            mv_limits: FullMvLimits {
                row_min,
                row_max,
                col_min,
                col_max,
            },
            step_param: model.step_param,
            allow_hp: self.allow_hp,
            force_integer_mv: self.force_integer_mv,
            forced_stop: i32::from(model.speed >= 2),
            iters_per_step: if model.speed == 1 { 2 } else { 1 },
        };
        let mv = good_motion_mv(
            &p,
            start,
            env.bd,
            h >= 16 && env.frame_min_dim() >= 720,
            model.search_method(self.qindex),
            model.speed,
        );
        let mut pred = vec![0; w * h];
        crate::inter_pred_enc::predict_inter_plane(
            luma,
            0,
            (col as usize, row as usize),
            (w, h),
            mv,
            (0, 0),
            0,
            env.bd,
            &mut pred,
            w,
        );
        let (variance, sse) = aom_dsp::dist::highbd_variance(
            &env.src_y[src_off..],
            env.stride,
            &pred,
            w,
            w,
            h,
            env.bd,
        );
        MotionSample {
            fullpel_mv: (mv.0 / 8, mv.1 / 8),
            sse,
            variance,
        }
    }
}

/// `SIMPLE_MOTION_DATA_TREE`, scoped to one superblock. A square probe starts
/// at its parent's full-pel result, or the superblock's nearest reference MV.
#[derive(Clone)]
pub(crate) struct SimpleMotionTree {
    root_size: usize,
    root_mv: (i32, i32),
    squares: HashMap<MotionBlock, MotionSample>,
    rectangles: HashMap<MotionBlock, [MotionSample; 4]>,
}

impl SimpleMotionTree {
    pub(crate) fn new(root_size: usize, nearest: (i32, i32)) -> Self {
        use crate::intrabc_search::get_fullmv_from_mv;
        Self {
            root_size,
            root_mv: (get_fullmv_from_mv(nearest.0), get_fullmv_from_mv(nearest.1)),
            squares: HashMap::new(),
            rectangles: HashMap::new(),
        }
    }

    fn square(&mut self, frame: &SimpleMotionFrame<'_>, block: MotionBlock) -> MotionSample {
        if let Some(&motion) = self.squares.get(&block) {
            return motion;
        }
        let motion = frame.probe(block, self.square_start(block));
        self.squares.insert(block, motion);
        motion
    }

    fn square_start(&self, (row, col, bsize): MotionBlock) -> (i32, i32) {
        if bsize < self.root_size {
            let parent_size = bsize + 3;
            let mi_size = MI_SIZE_WIDE_B[parent_size] as i32;
            let parent = (
                row / mi_size * mi_size,
                col / mi_size * mi_size,
                parent_size,
            );
            self.squares
                .get(&parent)
                .map_or(self.root_mv, |m| m.fullpel_mv)
        } else {
            self.root_mv
        }
    }

    fn square_samples(
        &mut self,
        frame: &SimpleMotionFrame<'_>,
        (row, col, bsize): MotionBlock,
    ) -> [MotionSample; 5] {
        let half = (MI_SIZE_WIDE_B[bsize] / 2) as i32;
        let split = bsize - 3;
        [
            self.square(frame, (row, col, bsize)),
            self.square(frame, (row, col, split)),
            self.square(frame, (row, col + half, split)),
            self.square(frame, (row + half, col, split)),
            self.square(frame, (row + half, col + half, split)),
        ]
    }

    fn partition_samples(
        &mut self,
        frame: &SimpleMotionFrame<'_>,
        block: MotionBlock,
    ) -> impl Iterator<Item = MotionSample> + use<> {
        use aom_dsp::entropy::partition::get_partition_subsize;
        let (row, col, bsize) = block;
        let squares = self.square_samples(frame, block);
        let start = squares[0].fullpel_mv;
        let rects = *self.rectangles.entry(block).or_insert_with(|| {
            let half = (MI_SIZE_WIDE_B[bsize] / 2) as i32;
            let horz = get_partition_subsize(bsize, 1) as usize;
            let vert = get_partition_subsize(bsize, 2) as usize;
            [
                frame.probe((row, col, horz), start),
                frame.probe((row + half, col, horz), start),
                frame.probe((row, col, vert), start),
                frame.probe((row, col + half, vert), start),
            ]
        });
        squares.into_iter().chain(rects)
    }

    fn partition_features(
        &mut self,
        frame: &SimpleMotionFrame<'_>,
        block: MotionBlock,
        neighbors: [Option<usize>; 2],
    ) -> [f32; 25] {
        let mut features = [0.0; 25];
        for (stats, sample) in features[..18]
            .chunks_exact_mut(2)
            .zip(self.partition_samples(frame, block))
        {
            stats.copy_from_slice(&sample.features());
        }
        append_context_features(&mut features[18..], frame, block.2, neighbors);
        features
    }

    /// `simple_motion_search_prune_rect` on unboosted GOOD inter frames.
    pub(crate) fn prune_rectangles(
        &mut self,
        frame: &SimpleMotionFrame<'_>,
        block: MotionBlock,
        neighbors: [Option<usize>; 2],
    ) -> [bool; 2] {
        let (row, col, bsize) = block;
        let size = (15 - bsize) / 3;
        let short_edge = frame.env.frame_min_dim();
        let res = usize::from(short_edge >= 480) + usize::from(short_edge >= 720);
        let threshold = if frame.screen_content_tools {
            if frame.model.speed < 3 {
                return [false; 2];
            }
            // Aggressiveness level 0 uses the same row at all resolutions.
            weights::SMS_RECT_THRESH_LOWER_SPEED[size]
        } else if frame.model.speed < 3 {
            weights::SMS_RECT_THRESH_LOWER_SPEED[res * 5 + size]
        } else {
            let agg = usize::from(!frame.boosted && frame.qindex <= 90);
            weights::SMS_RECT_THRESH[agg * 15 + res * 5 + size]
        };
        if threshold == 0.0 {
            return [false; 2];
        }
        let features = self.partition_features(frame, block, neighbors);
        let model = rect_model(size);
        let probabilities = if bsize == 15 || bsize == 3 {
            let p = softmax(model.predict::<4>(features));
            [p[1], p[2]]
        } else {
            let p = softmax(model.predict::<10>(features));
            [p[1], p[2]]
        };
        if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((row, col)) {
            aom_dsp::trace_out!(
                "[sms-rect] mi({row},{col}) bs={bsize} probabilities={probabilities:?} threshold={threshold}"
            );
        }
        probabilities.map(|p| p <= threshold)
    }

    /// Predict square splitting before the full partition search.
    pub(crate) fn split_pruning(
        &mut self,
        frame: &SimpleMotionFrame<'_>,
        block: MotionBlock,
        neighbors: [Option<usize>; 2],
    ) -> SplitPruning {
        let speed = frame.model.speed;
        if frame.screen_content_tools && speed < 3 {
            return SplitPruning::default();
        }
        let (row, col, bsize) = block;
        let mut features = [0.0; 17];
        for (dst, sample) in features[..10]
            .chunks_exact_mut(2)
            .zip(self.square_samples(frame, block))
        {
            dst.copy_from_slice(&sample.features());
        }
        append_context_features(&mut features[10..], frame, bsize, neighbors);
        let idx = (15 - bsize) / 3;
        let [score] = split_model(idx, speed < 3).predict(features);
        let short_edge = frame.env.frame_min_dim();
        let res_idx = usize::from(short_edge >= 480) + usize::from(short_edge >= 720);
        let threshold_idx = res_idx * 5 + idx;
        let (split_only, no_split) = if frame.screen_content_tools {
            (
                weights::SMS_SPLIT_THRESH_SCREEN_CONTENT[usize::from(res_idx > 0)][idx],
                weights::SMS_NO_SPLIT_THRESH_AGG_3[threshold_idx],
            )
        } else if speed < 3 {
            let i = (speed - 1) as usize;
            (
                weights::SMS_SPLIT_THRESH_LOWER_SPEED[i][threshold_idx],
                weights::SMS_NO_SPLIT_THRESH_LOWER_SPEED[i][threshold_idx],
            )
        } else {
            (
                weights::SMS_SPLIT_THRESH_AGG_3[threshold_idx],
                weights::SMS_NO_SPLIT_THRESH_AGG_3[threshold_idx],
            )
        };
        let rect_scale = if res_idx == 2 { 3.0 } else { 2.0 };
        if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((row, col)) {
            aom_dsp::trace_out!(
                "[sms-split] mi({row},{col}) bs={bsize} score={score:?} no_split={no_split}"
            );
        }
        SplitPruning {
            square_split_only: score > split_only,
            disable_square_split: !frame.screen_content_tools && score < no_split,
            disable_rectangular_split: speed == 3 && score < rect_scale * no_split,
        }
    }

    /// `av1_simple_motion_search_early_term_none`, with libaom's ordered
    /// 28 inputs and its per-size linear classifier.
    pub(crate) fn terminate_none(
        &mut self,
        frame: &SimpleMotionFrame<'_>,
        block: MotionBlock,
        neighbors: [Option<usize>; 2],
        none: PartRdStats,
    ) -> bool {
        let (row, col, bsize) = block;
        let mut features = [0.0f32; 28];
        features[..25].copy_from_slice(&self.partition_features(frame, block, neighbors));
        features[25] = (none.rate as f32).ln_1p();
        features[26] = (none.dist as f32).ln_1p();
        features[27] = (none.rdcost as f32).ln_1p();
        let (mean, std, model) = match bsize {
            15 => (
                &weights::TERM_NONE_MEAN_128,
                &weights::TERM_NONE_STD_128,
                &weights::TERM_NONE_MODEL_128,
            ),
            12 => (
                &weights::TERM_NONE_MEAN_64,
                &weights::TERM_NONE_STD_64,
                &weights::TERM_NONE_MODEL_64,
            ),
            9 => (
                &weights::TERM_NONE_MEAN_32,
                &weights::TERM_NONE_STD_32,
                &weights::TERM_NONE_MODEL_32,
            ),
            6 => (
                &weights::TERM_NONE_MEAN_16,
                &weights::TERM_NONE_STD_16,
                &weights::TERM_NONE_MODEL_16,
            ),
            _ => unreachable!("the NONE classifier accepts square blocks from 16x16 to 128x128"),
        };
        let mut score = 0.0f32;
        for i in 0..features.len() {
            score += model[i] * (features[i] - mean[i]) / std[i];
        }
        score += model[features.len()];
        if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((row, col)) {
            aom_dsp::trace_out!(
                "[sms-none] mi({row},{col}) bs={bsize} score={score:?} features={features:?}"
            );
        }
        score >= 0.0
    }

    /// `av1_ml_early_term_after_split` at GOOD speeds 1 and 2.
    pub(crate) fn terminate_after_split(
        &mut self,
        frame: &SimpleMotionFrame<'_>,
        (row, col, bsize): MotionBlock,
        best_rd: i64,
        partition_rd: [i64; 2],
        split_rd: [i64; 4],
        split_min_dims: [[u8; 2]; 4],
    ) -> bool {
        if best_rd <= 0 || best_rd == i64::MAX {
            return false;
        }
        type Params = ([&'static [f32]; 2], [&'static [f32]; 2], [f32; 2]);
        let (kernels, biases, thresholds): Params = match bsize {
            15 | 12 => (
                [
                    &weights::TERM_SPLIT_WEIGHTS_64_LAYER_0,
                    &weights::TERM_SPLIT_WEIGHTS_64_LAYER_1,
                ],
                [
                    &weights::TERM_SPLIT_BIAS_64_LAYER_0,
                    &weights::TERM_SPLIT_BIAS_64_LAYER_1,
                ],
                [-1.2, -2.0],
            ),
            9 => (
                [
                    &weights::TERM_SPLIT_WEIGHTS_32_LAYER_0,
                    &weights::TERM_SPLIT_WEIGHTS_32_LAYER_1,
                ],
                [
                    &weights::TERM_SPLIT_BIAS_32_LAYER_0,
                    &weights::TERM_SPLIT_BIAS_32_LAYER_1,
                ],
                [-2.3, -2.6],
            ),
            6 => (
                [
                    &weights::TERM_SPLIT_WEIGHTS_16_LAYER_0,
                    &weights::TERM_SPLIT_WEIGHTS_16_LAYER_1,
                ],
                [
                    &weights::TERM_SPLIT_BIAS_16_LAYER_0,
                    &weights::TERM_SPLIT_BIAS_16_LAYER_1,
                ],
                [-2.4, -2.0],
            ),
            3 => (
                [
                    &weights::TERM_SPLIT_WEIGHTS_8_LAYER_0,
                    &weights::TERM_SPLIT_WEIGHTS_8_LAYER_1,
                ],
                [
                    &weights::TERM_SPLIT_BIAS_8_LAYER_0,
                    &weights::TERM_SPLIT_BIAS_8_LAYER_1,
                ],
                [-1.4, -1.0],
            ),
            _ => return false,
        };
        let mut features = [0.0; 31];
        let dc_q = i32::from(av1_dc_quant_qtx(frame.qindex, 0, frame.env.bd)) >> (frame.env.bd - 8);
        let side = BLK_W_B[bsize] as f32;
        features[0] = (dc_q as f32 / 4.0).ln_1p();
        features[1] = (best_rd as f32 / side / side / 1024.0).ln_1p();
        let rd_features = |rd: i64| {
            if rd > 0 && rd < i64::MAX {
                [1.0, rd as f32 / best_rd as f32]
            } else {
                [0.0, 1.0]
            }
        };
        for (dst, rd) in features[2..6].chunks_exact_mut(2).zip(partition_rd) {
            dst.copy_from_slice(&rd_features(rd));
        }
        for ((dst, rd), dims) in features[6..22]
            .chunks_exact_mut(4)
            .zip(split_rd)
            .zip(split_min_dims)
        {
            let [valid, ratio] = rd_features(rd);
            dst.copy_from_slice(&[valid, ratio, f32::from(dims[0]), f32::from(dims[1])]);
        }
        for (dst, sample) in features[22..]
            .iter_mut()
            .zip(self.partition_samples(frame, (row, col, bsize)))
        {
            *dst = (sample.variance as f32).ln_1p();
        }
        let mut logits = [0.0];
        nn_predict_dispatched(
            &features,
            &[biases[0].len()],
            &kernels,
            &biases,
            1,
            true,
            &mut logits,
        );
        let [score] = logits;
        let threshold = thresholds[usize::from(frame.env.frame_min_dim() >= 480)];
        if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((row, col)) {
            aom_dsp::trace_out!(
                "[sms-after-split] mi({row},{col}) bs={bsize} score={score:?} threshold={threshold} features={features:?}"
            );
        }
        score < threshold
    }

    /// Compare the motion-predicted RD of the two four-way partitions.
    pub(crate) fn prune_four_way(
        &self,
        frame: &SimpleMotionFrame<'_>,
        block: MotionBlock,
        subsizes: [usize; 2],
        rates: [i32; 2],
    ) -> [bool; 2] {
        let (row, col, bsize) = block;
        let start = self
            .squares
            .get(&block)
            .map_or_else(|| self.square_start(block), |sample| sample.fullpel_mv);
        let quarter = (MI_SIZE_WIDE_B[bsize] / 4) as i32;
        let costs: [i64; 2] = std::array::from_fn(|dir| {
            let dist = (0..4)
                .map(|i| {
                    let (y, x) = if dir == 0 {
                        (row + i * quarter, col)
                    } else {
                        (row, col + i * quarter)
                    };
                    i64::from(frame.probe((y, x, subsizes[dir]), start).sse)
                })
                .sum();
            crate::rd::rdcost(frame.env.rdmult, rates[dir], dist)
        });
        [costs[0] <= costs[1], costs[1] <= costs[0]]
    }
}

fn append_context_features(
    dst: &mut [f32],
    frame: &SimpleMotionFrame<'_>,
    bsize: usize,
    neighbors: [Option<usize>; 2],
) {
    let dc_q = i32::from(av1_dc_quant_qtx(frame.qindex, 0, frame.env.bd)) >> (frame.env.bd - 8);
    dst[0] = ((dc_q * dc_q) as f32 / 256.0).ln_1p();
    for (stats, neighbor) in dst[1..].chunks_exact_mut(3).zip(neighbors) {
        let size = neighbor.unwrap_or(bsize);
        stats[0] = u8::from(neighbor.is_some()) as f32;
        stats[1] = MI_SIZE_WIDE_B[size].ilog2() as f32;
        stats[2] = MI_SIZE_HIGH_B[size].ilog2() as f32;
    }
}

#[derive(Default)]
pub(crate) struct SplitPruning {
    pub square_split_only: bool,
    pub disable_square_split: bool,
    pub disable_rectangular_split: bool,
}

struct MotionModel<const N: usize> {
    mean: &'static [f32; N],
    std: &'static [f32; N],
    kernels: [&'static [f32]; 2],
    biases: [&'static [f32]; 2],
}

impl<const N: usize> MotionModel<N> {
    fn predict<const CLASSES: usize>(&self, mut features: [f32; N]) -> [f32; CLASSES] {
        for ((f, mean), std) in features.iter_mut().zip(self.mean).zip(self.std) {
            *f = (*f - mean) / std;
        }
        let mut logits = [0.0; CLASSES];
        nn_predict_dispatched(
            &features,
            &[self.biases[0].len()],
            &self.kernels,
            &self.biases,
            CLASSES,
            true,
            &mut logits,
        );
        logits
    }
}

fn split_model(idx: usize, lower_speed: bool) -> &'static MotionModel<17> {
    static MODELS: [[MotionModel<17>; 5]; 2] = [
        [
            MotionModel {
                mean: &weights::SMS_SPLIT_MEAN_128,
                std: &weights::SMS_SPLIT_STD_128,
                kernels: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_KERNEL_128,
                    &weights::SMS_SPLIT_LOGITS_KERNEL_128,
                ],
                biases: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_BIAS_128,
                    &weights::SMS_SPLIT_LOGITS_BIAS_128,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MEAN_64,
                std: &weights::SMS_SPLIT_STD_64,
                kernels: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_KERNEL_64,
                    &weights::SMS_SPLIT_LOGITS_KERNEL_64,
                ],
                biases: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_BIAS_64,
                    &weights::SMS_SPLIT_LOGITS_BIAS_64,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MEAN_32,
                std: &weights::SMS_SPLIT_STD_32,
                kernels: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_KERNEL_32,
                    &weights::SMS_SPLIT_LOGITS_KERNEL_32,
                ],
                biases: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_BIAS_32,
                    &weights::SMS_SPLIT_LOGITS_BIAS_32,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MEAN_16,
                std: &weights::SMS_SPLIT_STD_16,
                kernels: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_KERNEL_16,
                    &weights::SMS_SPLIT_LOGITS_KERNEL_16,
                ],
                biases: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_BIAS_16,
                    &weights::SMS_SPLIT_LOGITS_BIAS_16,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MEAN_8,
                std: &weights::SMS_SPLIT_STD_8,
                kernels: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_KERNEL_8,
                    &weights::SMS_SPLIT_LOGITS_KERNEL_8,
                ],
                biases: [
                    &weights::SMS_SPLIT_HIDDENLAYER_0_BIAS_8,
                    &weights::SMS_SPLIT_LOGITS_BIAS_8,
                ],
            },
        ],
        [
            MotionModel {
                mean: &weights::SMS_SPLIT_MODEL_1_MEAN_128,
                std: &weights::SMS_SPLIT_MODEL_1_STD_128,
                kernels: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_KERNEL_128,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_KERNEL_128,
                ],
                biases: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_BIAS_128,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_BIAS_128,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MODEL_1_MEAN_64,
                std: &weights::SMS_SPLIT_MODEL_1_STD_64,
                kernels: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_KERNEL_64,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_KERNEL_64,
                ],
                biases: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_BIAS_64,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_BIAS_64,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MODEL_1_MEAN_32,
                std: &weights::SMS_SPLIT_MODEL_1_STD_32,
                kernels: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_KERNEL_32,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_KERNEL_32,
                ],
                biases: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_BIAS_32,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_BIAS_32,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MODEL_1_MEAN_16,
                std: &weights::SMS_SPLIT_MODEL_1_STD_16,
                kernels: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_KERNEL_16,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_KERNEL_16,
                ],
                biases: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_BIAS_16,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_BIAS_16,
                ],
            },
            MotionModel {
                mean: &weights::SMS_SPLIT_MODEL_1_MEAN_8,
                std: &weights::SMS_SPLIT_MODEL_1_STD_8,
                kernels: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_KERNEL_8,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_KERNEL_8,
                ],
                biases: [
                    &weights::SMS_SPLIT_MODEL_1_HIDDENLAYER_0_BIAS_8,
                    &weights::SMS_SPLIT_MODEL_1_LOGITS_BIAS_8,
                ],
            },
        ],
    ];
    &MODELS[usize::from(lower_speed)][idx]
}

fn rect_model(idx: usize) -> MotionModel<25> {
    match idx {
        0 => MotionModel {
            mean: &weights::SMS_RECT_MEAN_128,
            std: &weights::SMS_RECT_STD_128,
            kernels: [
                &weights::SMS_RECT_LAYER_0_KERNEL_128,
                &weights::SMS_RECT_LOGITS_KERNEL_128,
            ],
            biases: [
                &weights::SMS_RECT_LAYER_0_BIAS_128,
                &weights::SMS_RECT_LOGITS_BIAS_128,
            ],
        },
        1 => MotionModel {
            mean: &weights::SMS_RECT_MEAN_64,
            std: &weights::SMS_RECT_STD_64,
            kernels: [
                &weights::SMS_RECT_LAYER_0_KERNEL_64,
                &weights::SMS_RECT_LOGITS_KERNEL_64,
            ],
            biases: [
                &weights::SMS_RECT_LAYER_0_BIAS_64,
                &weights::SMS_RECT_LOGITS_BIAS_64,
            ],
        },
        2 => MotionModel {
            mean: &weights::SMS_RECT_MEAN_32,
            std: &weights::SMS_RECT_STD_32,
            kernels: [
                &weights::SMS_RECT_LAYER_0_KERNEL_32,
                &weights::SMS_RECT_LOGITS_KERNEL_32,
            ],
            biases: [
                &weights::SMS_RECT_LAYER_0_BIAS_32,
                &weights::SMS_RECT_LOGITS_BIAS_32,
            ],
        },
        3 => MotionModel {
            mean: &weights::SMS_RECT_MEAN_16,
            std: &weights::SMS_RECT_STD_16,
            kernels: [
                &weights::SMS_RECT_LAYER_0_KERNEL_16,
                &weights::SMS_RECT_LOGITS_KERNEL_16,
            ],
            biases: [
                &weights::SMS_RECT_LAYER_0_BIAS_16,
                &weights::SMS_RECT_LOGITS_BIAS_16,
            ],
        },
        4 => MotionModel {
            mean: &weights::SMS_RECT_MEAN_8,
            std: &weights::SMS_RECT_STD_8,
            kernels: [
                &weights::SMS_RECT_LAYER_0_KERNEL_8,
                &weights::SMS_RECT_LOGITS_KERNEL_8,
            ],
            biases: [
                &weights::SMS_RECT_LAYER_0_BIAS_8,
                &weights::SMS_RECT_LOGITS_BIAS_8,
            ],
        },
        _ => unreachable!("the rect model accepts square blocks from 8x8 to 128x128"),
    }
}

struct MotionStats {
    sum: f32,
    sum_sq: f32,
    min_abs: f32,
    max_abs: f32,
}

impl MotionStats {
    fn new() -> Self {
        Self {
            sum: 0.0,
            sum_sq: 0.0,
            min_abs: f32::MAX,
            max_abs: 0.0,
        }
    }

    fn add(&mut self, value: f32) {
        self.sum += value;
        self.sum_sq += value * value;
        self.min_abs = self.min_abs.min(value.abs());
        self.max_abs = self.max_abs.max(value.abs());
    }

    fn mean(&self) -> f32 {
        self.sum / 64.0
    }

    fn variance(&self) -> f32 {
        let mean = self.mean();
        self.sum_sq / 64.0 - mean * mean
    }
}
