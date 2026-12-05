//! Regular compound prediction and the GOOD two-reference mode search.

use aom_dsp::inter::{
    CompoundRefPlane, build_compound_inter_predictor, compound::DistWtdWeights, scale::ScaleFactors,
};

use aom_dsp::entropy::partition::mode_context_analyzer;

use crate::encode_sb::{LeafWinner, SbEncodeEnv};
use crate::inter_frame::RefFrame;
use crate::inter_pack::InterMotionSyntax;
use crate::rdopt_mv::{
    BlockEdges, IdxMask, Mv, PredMode, REF_CAT_LEVEL, RefMvRow, get_single_mode,
};
use crate::rdopt_single_state::{
    CompoundRows, SingleStates, compound_skip_by_single_states, inter_offset,
};
use crate::tx_search::{BLK_H_B, BLK_W_B};

use super::{
    BlockMotionMode, CompoundMotion, CompoundPair, FilterTrial, InterBest, InterLeafArgs,
    IrdScratch, MotionPrediction, evaluate_inter_prediction, predict_inter_plane, rdcost,
};
use crate::compound_type::{
    MAX_COMP_RD_STATS, TOP_COMP_AVG_EST_RD_COUNT, check_txfm_eval, compute_sse_plane,
    prune_comp_eval_using_comp_avg_est_rd, push_comp_avg_est_rd,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Block {
    pub(crate) refs: [i8; 2],
    pub(crate) vectors: [(i32, i32); 2],
    pub(crate) filter: u8,
}

impl Block {
    pub(super) fn with_filter(self, filter: u8) -> Self {
        Self { filter, ..self }
    }

    pub(crate) fn from_winner(winner: &LeafWinner) -> Option<Self> {
        Some(Self {
            refs: [winner.ref_frame0, winner.ref_frame1],
            vectors: [(winner.mv_row, winner.mv_col), winner.second_mv()?],
            filter: winner.interp_filter,
        })
    }

    pub(crate) fn predict(
        self,
        env: &SbEncodeEnv<'_>,
        (mi_row, mi_col): (i32, i32),
        bsize: usize,
        plane: usize,
        dst: &mut [u16],
    ) {
        let sx = if plane == 0 { 0 } else { env.ss_x };
        let sy = if plane == 0 { 0 } else { env.ss_y };
        let (bw, bh) = (BLK_W_B[bsize], BLK_H_B[bsize]);
        let (width, height) = (bw >> sx, bh >> sy);
        let (x, y) = ((mi_col as usize * 4) >> sx, (mi_row as usize * 4) >> sy);
        let scale = ScaleFactors::for_frame(
            env.frame_width,
            env.frame_height,
            env.frame_width,
            env.frame_height,
        );
        let clamp = |mv: i32, mi: i32, extent: i32, block: usize, sub: usize| {
            let scale = 2 >> sub;
            let pad = (4 + (block >> sub) as i32) * 16;
            let lo = -mi * 32 * scale - pad;
            let hi = ((extent - mi) * 32 - block as i32 * 8) * scale + pad - 16;
            (mv * scale).clamp(lo, hi) / scale
        };
        let refs = env
            .ref_frame
            .expect("compound prediction uses two references");
        let pair = std::array::from_fn(|i| {
            let RefFrame {
                y,
                u,
                v,
                stride,
                stride_uv,
                width,
                height,
                width_uv,
                height_uv,
                ..
            } = refs[(self.refs[i] - 1) as usize].expect("active reference");
            let (plane, stride, w, h) = match plane {
                0 => (y, *stride, *width, *height),
                1 => (u, *stride_uv, *width_uv, *height_uv),
                _ => (v, *stride_uv, *width_uv, *height_uv),
            };
            let (row, col) = self.vectors[i];
            CompoundRefPlane {
                plane,
                stride,
                w,
                h,
                sf: &scale,
                mv: (
                    clamp(row, mi_row, env.mi_rows, bh, sy),
                    clamp(col, mi_col, env.mi_cols, bw, sx),
                ),
                raw_mv: (row, col),
            }
        });
        build_compound_inter_predictor(
            pair,
            dst,
            0,
            width,
            x,
            y,
            width,
            height,
            sx,
            sy,
            usize::from(self.filter),
            usize::from(self.filter),
            u32::from(env.bd),
            DistWtdWeights {
                fwd_offset: 0,
                bck_offset: 0,
                use_dist_wtd_comp_avg: false,
            },
        );
    }
}

/// Order of NEAREST_NEARESTMV reference pairs in av1_default_mode_order.
pub(crate) const REFERENCE_PAIRS: [[i8; 2]; 16] = [
    [1, 7],
    [2, 7],
    [3, 7],
    [4, 7],
    [1, 5],
    [2, 5],
    [3, 5],
    [4, 5],
    [1, 6],
    [2, 6],
    [3, 6],
    [4, 6],
    [1, 2],
    [1, 3],
    [1, 4],
    [5, 7],
];

type SingleNewMv = [[Option<(i32, i32)>; 8]; 3];

struct AverageRecord {
    initial: Block,
    residual: Option<(i32, i64)>,
}

struct AverageSearch {
    top: [i64; TOP_COMP_AVG_EST_RD_COUNT],
    // GOOD speed 3 reuses the type decision for matching reference vectors.
    // Reused estimates do not occupy another spot in the shortlist.
    records: Vec<AverageRecord>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn search(
    candidates: &[InterLeafArgs<'_>],
    pairs: &[CompoundPair],
    single_newmv: &SingleNewMv,
    single_modes: &[Option<PredMode>; 8],
    single_rd: &[i64; 8],
    single_model_rd: &[[[i64; 8]; 3]; 4],
    shortlist: Option<(&SingleStates, i32)>,
    scratch: &mut IrdScratch,
    best: &mut Option<InterBest>,
    best_skip_rd: &mut i64,
    bound: i64,
) {
    use PredMode::*;

    let mv = |(row, col): (i32, i32)| Mv::new(row as i16, col as i16);
    let single_rows = shortlist.map(|_| {
        let mut rows: [RefMvRow; 8] = std::array::from_fn(|_| RefMvRow::default());
        let mut globals = [Mv::default(); 8];
        for a in candidates {
            let index = a.ref_frame_id as usize;
            rows[index].count = a.ref_mv_count as usize;
            if let Some(search) = &a.motion_search {
                for (dst, entry) in rows[index].this_mv.iter_mut().zip(search.stack) {
                    *dst = mv(entry);
                }
            }
            globals[index] = mv(a.global_mv);
        }
        (rows, globals)
    });
    let pairs = pairs.iter().filter(|pair| {
        crate::rdopt_skip::in_single_ref_cutoff(
            single_rd,
            i32::from(pair.refs[0]),
            i32::from(pair.refs[1]),
        )
    });
    let mut average_search = AverageSearch {
        top: [i64::MAX; TOP_COMP_AVG_EST_RD_COUNT],
        records: Vec::new(),
    };
    let mut try_mode = |pair: &CompoundPair, mode| {
        if candidates[0]
            .transform_search
            .as_ref()
            .is_some_and(|search| !search.allows_compound_mode(mode as i32, pair.refs))
        {
            return;
        }
        if !pair.allow_extended_modes
            && matches!(mode, NewNearestMv | NearestNewMv | NewNearMv | NearNewMv)
        {
            return;
        }
        if let (Some((states, level)), Some((rows, globals))) = (shortlist, &single_rows) {
            let stack = RefMvRow {
                count: usize::from(pair.stack.ref_mv_count),
                this_mv: pair.stack.stack.map(mv),
                comp_mv: pair.stack.comp_stack.map(mv),
                ..Default::default()
            };
            if compound_skip_by_single_states(
                states,
                level,
                mode,
                pair.refs.map(i32::from),
                &CompoundRows {
                    compound: &stack,
                    single: pair.refs.map(|r| &rows[r as usize]),
                },
                globals,
            ) {
                return;
            }
        }
        if crate::rdopt_skip::skip_compound_using_best_single_mode_ref(
            mode,
            pair.refs.map(i32::from),
            single_modes,
            2,
        ) {
            return;
        }
        let Some(first) = candidates.iter().find(|a| a.ref_frame_id == pair.refs[0]) else {
            return;
        };
        // The poor-reference mask is indexed by the first reference and
        // retains only NEW_NEWMV among the compound modes.
        if mode != NewNewMv && !first.search_fixed_mv {
            return;
        }
        let Some(second) = candidates.iter().find(|a| a.ref_frame_id == pair.refs[1]) else {
            return;
        };
        let mut budget = best.as_ref().map_or(bound, |w| w.rdcost);
        let modes = [
            get_single_mode(mode, 0).unwrap(),
            get_single_mode(mode, 1).unwrap(),
        ];
        let attempts =
            crate::rdopt_mv::get_drl_refmv_count(mode, usize::from(pair.stack.ref_mv_count));
        let indices = compound_indices(
            first,
            pair,
            mode,
            modes,
            attempts,
            single_newmv,
            budget,
            scratch,
        );
        for index in (0..attempts).filter(|&index| indices.get(index)) {
            let model_rd = |side: usize| {
                single_model_rd[inter_offset(modes[side])][index][pair.refs[side] as usize]
            };
            if let Some((winner, skip_rd)) = evaluate_trial(
                [first, second],
                pair,
                mode,
                modes,
                index as i32,
                single_newmv,
                scratch,
                budget,
                *best_skip_rd,
                best.as_ref().map_or(i64::MAX, |w| w.luma_skip_rd),
                model_rd(0).min(model_rd(1)),
                &mut average_search,
            ) && winner.rdcost < budget
            {
                budget = winner.rdcost;
                *best = Some(winner);
                *best_skip_rd = skip_rd;
            }
        }
    };
    for pair in pairs.clone() {
        try_mode(pair, NearestNearestMv);
    }
    // After NEAREST_NEARESTMV, LAST+BWDREF advances before the other pairs.
    for pair in pairs
        .clone()
        .find(|pair| pair.refs == [1, 5])
        .into_iter()
        .chain(pairs.filter(|pair| pair.refs != [1, 5]))
    {
        for mode in [
            NearNearMv,
            NewNewMv,
            NewNearestMv,
            NearestNewMv,
            NewNearMv,
            NearNewMv,
            GlobalGlobalMv,
        ] {
            try_mode(pair, mode);
        }
    }
}

fn compound_mode_rate(a: &InterLeafArgs<'_>, pair: &CompoundPair, mode: PredMode) -> i32 {
    let context = mode_context_analyzer(pair.stack.mode_context, true);
    a.costs.intra_inter_cost[a.intra_inter_ctx as usize][1]
        + pair.reference_rate
        + a.costs.compound.mode[context as usize]
            [mode as usize - PredMode::NearestNearestMv as usize]
}

#[allow(clippy::too_many_arguments)]
fn compound_indices(
    a: &InterLeafArgs<'_>,
    pair: &CompoundPair,
    mode: PredMode,
    modes: [PredMode; 2],
    attempts: usize,
    single_newmv: &SingleNewMv,
    budget: i64,
    scratch: &mut IrdScratch,
) -> IdxMask {
    if attempts == 1 {
        return IdxMask(1);
    }
    let Some(motion) = &a.motion_search else {
        return IdxMask::EMPTY;
    };
    let near = usize::from(mode.have_nearmv());
    let count = usize::from(pair.stack.ref_mv_count);
    let weight = std::array::from_fn(|i| pair.stack.weight[i] as u16);
    let reference_rate =
        a.costs.intra_inter_cost[a.intra_inter_ctx as usize][1] + pair.reference_rate;
    let estimate_rate = compound_mode_rate(a, pair, mode);
    let screen_translation = near != 0 && BLK_W_B[a.bsize] * BLK_H_B[a.bsize] > 64;
    let mv = |(row, col): (i32, i32)| Mv::new(row as i16, col as i16);
    let stack = RefMvRow {
        count,
        this_mv: pair.stack.stack.map(mv),
        comp_mv: pair.stack.comp_stack.map(mv),
        ..Default::default()
    };
    let globals = [mv(pair.stack.global_mv), mv(pair.stack.global_mv1)];
    let edges = BlockEdges {
        left: -a.mi_col * 32,
        right: (a.mi_cols - a.mi_col - BLK_W_B[a.bsize] as i32 / 4) * 32,
        top: -a.mi_row * 32,
        bottom: (a.mi_rows - a.mi_row - BLK_H_B[a.bsize] as i32 / 4) * 32,
    };
    let mut good = IdxMask::EMPTY;
    let mut estimates = [None; 3];
    for index in 0..attempts {
        if index > 0
            && pair.refs.iter().any(|r| matches!(r, 2 | 3))
            && weight[index + near] < REF_CAT_LEVEL
        {
            continue;
        }
        if modes.iter().enumerate().any(|(side, &mode)| {
            mode == PredMode::NewMv && single_newmv[index][pair.refs[side] as usize].is_none()
        }) {
            continue;
        }
        let syntax = InterMotionSyntax {
            ref_idx: index as i32,
            count: count as i32,
            weight,
            delta: (0, 0),
            precision: motion.precision,
        };
        let drl_rate = syntax.drl_rate(mode as i32, a.costs);
        if rdcost(a.rdmult, reference_rate + drl_rate, 0) > budget {
            continue;
        }
        good.set(index);
        if screen_translation {
            // libaom estimates the luma predictor with the stack MV in the
            // NEWMV slot before searching that slot's compound motion.
            let mut vectors = [Mv::default(); 2];
            let rate = estimate_rate + drl_rate;
            let limits = motion.model.block_mv_limits(a);
            let valid = crate::rdopt_mv::build_cur_mv(
                &mut vectors,
                mode,
                true,
                index,
                false,
                &stack,
                globals,
                motion.precision == crate::intrabc_search::MV_SUBPEL_HIGH,
                motion.precision == crate::intrabc_search::MV_SUBPEL_NONE,
                edges,
                limits,
            );
            estimates[index] = Some(if valid && rdcost(a.rdmult, rate, 0) <= budget {
                super::simple_translation_rd(
                    a,
                    &mut scratch.pred,
                    (0, 0),
                    rate,
                    MotionPrediction {
                        compound: Some(Block {
                            refs: pair.refs,
                            vectors: vectors.map(|mv| (i32::from(mv.row), i32::from(mv.col))),
                            filter: 0,
                        }),
                        ..Default::default()
                    },
                )
            } else {
                i64::MAX
            });
        }
    }
    if screen_translation {
        super::translation_indices(estimates, budget, 1.05)
    } else {
        good
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_trial(
    args: [&InterLeafArgs<'_>; 2],
    pair: &CompoundPair,
    mode: PredMode,
    modes: [PredMode; 2],
    index: i32,
    single_newmv: &SingleNewMv,
    scratch: &mut IrdScratch,
    budget: i64,
    best_skip_rd: i64,
    best_luma_skip_rd: i64,
    single_model_rd: i64,
    average_search: &mut AverageSearch,
) -> Option<(InterBest, i64)> {
    use PredMode::*;

    let [a, b] = args;
    let motion = a.motion_search.as_ref()?;
    let transform = a.transform_search.as_ref()?;
    if budget != i64::MAX
        && pair
            .tpl_prune
            .is_some_and(|prune| prune.skip(mode, transform))
    {
        return None;
    }
    if matches!(mode, NewNearMv | NearNewMv)
        && (transform.cpu_used >= 3
            || transform.cpu_used == 2 && transform.env.frame_min_dim() <= 480)
    {
        return None;
    }
    if mode == GlobalGlobalMv
        && (!a.enable_global_motion || a.global_warp.is_some() || b.global_warp.is_some())
    {
        return None;
    }
    let near = i32::from(mode.have_nearmv());
    let count = i32::from(pair.stack.ref_mv_count);
    let stack = |side, offset: i32| {
        if side == 0 {
            pair.stack.stack[offset as usize]
        } else {
            pair.stack.comp_stack[offset as usize]
        }
    };
    let global = [pair.stack.global_mv, pair.stack.global_mv1];
    let bases = [stack(0, index + near), stack(1, index + near)];
    let mut vectors = [(0, 0); 2];
    for (side, single) in modes.into_iter().enumerate() {
        vectors[side] = match single {
            NewMv => single_newmv[index as usize][pair.refs[side] as usize]?,
            GlobalMv => global[side],
            NearestMv if count > 0 => stack(side, 0),
            NearMv if count > index + 1 => stack(side, index + 1),
            _ => global[side],
        };
    }
    let mut block = Block {
        refs: pair.refs,
        vectors,
        filter: 0,
    };
    let context = mode_context_analyzer(pair.stack.mode_context, true);
    let compound_rate = compound_mode_rate(a, pair, mode) + pair.average_rate;
    let mut syntax = InterMotionSyntax {
        ref_idx: index,
        count,
        weight: std::array::from_fn(|i| pair.stack.weight[i] as u16),
        delta: (0, 0),
        precision: motion.precision,
    };
    let drl_rate = syntax.drl_rate(mode as i32, a.costs);
    if rdcost(a.rdmult, compound_rate + drl_rate, 0) > budget {
        return None;
    }
    let motion_rate = |vectors: [(i32, i32); 2]| -> i32 {
        modes
            .into_iter()
            .enumerate()
            .filter(|&(_, mode)| mode == NewMv)
            .map(|(side, _)| {
                crate::inter_me::mv_bit_cost(
                    vectors[side],
                    bases[side],
                    &motion.costs.joint_mv,
                    &motion.costs.dv_costs[0],
                    &motion.costs.dv_costs[1],
                    crate::inter_me::MV_COST_WEIGHT,
                )
            })
            .sum()
    };
    let initial_mv_rate = motion_rate(vectors);
    let initial = block;
    let cached = average_search
        .records
        .iter()
        .find(|saved| saved.initial == initial);
    if mode.have_newmv() && cached.is_none() {
        block.vectors = refine_motion(args, modes, block.vectors, bases)?;
        if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((a.mi_row, a.mi_col)) {
            aom_dsp::trace_out!(
                "[compound-refine] bs={} refs={:?} mode={} drl={index} bases={bases:?} starts={vectors:?} mv={:?}",
                a.bsize,
                pair.refs,
                mode as i32,
                block.vectors,
            );
        }
    }
    let mut delta = [(0, 0); 2];
    for (side, single) in modes.into_iter().enumerate() {
        if single == NewMv {
            let mv = block.vectors[side];
            let base = bases[side];
            delta[side] = (mv.0 - base.0, mv.1 - base.1);
        }
    }
    let mv_rate = motion_rate(block.vectors);
    syntax.delta = delta[0];
    let average_rd = if let Some(cached) = cached {
        let (rate, dist) = cached.residual?;
        rdcost(a.rdmult, rate + initial_mv_rate, dist)
    } else {
        estimate_average_rd(
            a,
            transform,
            scratch,
            (initial, block),
            pair.average_rate,
            (initial_mv_rate, mv_rate),
            budget,
            best_luma_skip_rd,
            average_search,
        )?
    };
    if (average_rd >> 4) * 11 > budget {
        return None;
    }
    // The compound-type search can record this predictor for another mode
    // before motion-mode search rejects a zero NEWMV delta.
    if (0..2).any(|side| modes[side] == NewMv && delta[side] == (0, 0)) {
        return None;
    }
    let (interp_filter, interp_rate, residual, skip_rd) = evaluate_inter_prediction(
        a,
        scratch,
        block.vectors[0],
        compound_rate + drl_rate + mv_rate,
        budget,
        best_skip_rd,
        MotionPrediction {
            compound: Some(block),
            interp_ctx: Some(pair.interp_ctx),
            single_model_rd: Some(single_model_rd),
            ..Default::default()
        },
        FilterTrial::Search(None),
        &mut None,
    )?;
    let mode_rate = compound_rate + drl_rate + mv_rate + interp_rate;
    let rate = mode_rate + residual.rate;
    let dist = residual.dist;
    let rd = rdcost(a.rdmult, rate, dist);
    if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((a.mi_row, a.mi_col)) {
        aom_dsp::trace_out!(
            "[compound-mode] bs={} refs={:?} mode={} drl={index} mv={:?} skip={} drl_rate={drl_rate} ref_rate={} rd={rd} rate={rate} dist={dist} mode_rate={mode_rate} mv_rate={mv_rate} budget={budget}",
            a.bsize,
            pair.refs,
            mode as i32,
            block.vectors,
            residual.tx_type_map.is_empty(),
            pair.reference_rate,
        );
    }
    let result = InterBest {
        mode: mode as i32,
        interp_filter,
        motion_mode: BlockMotionMode {
            compound: Some(CompoundMotion {
                second_ref: pair.refs[1],
                second_mv: block.vectors[1],
                second_delta: delta[1],
            }),
            ..Default::default()
        },
        ref_frame0: pair.refs[0],
        mv_row: block.vectors[0].0,
        mv_col: block.vectors[0].1,
        mode_context: context,
        motion: Some(syntax),
        skip_txfm: residual.estimate.is_none() && residual.tx_type_map.is_empty(),
        skippable: residual.skippable,
        tx_type_map: residual.tx_type_map,
        inter_tx_size: residual.inter_tx_size,
        rate,
        dist,
        rdcost: rd,
        luma_rdcost: rdcost(a.rdmult, mode_rate + residual.luma_rate, residual.luma_dist),
        luma_skip_rd: scratch.luma_skip_rd,
        mode_rate,
    };
    scratch.remember_estimate(&result, residual.estimate);
    Some((result, skip_rd))
}

/// `av1_compound_type_rd`'s preliminary luma decision for COMPOUND_AVERAGE.
#[allow(clippy::too_many_arguments)]
fn estimate_average_rd(
    a: &InterLeafArgs<'_>,
    transform: &super::InterTransformSearch<'_>,
    scratch: &mut IrdScratch,
    (initial, block): (Block, Block),
    rate: i32,
    (initial_mv_rate, refined_mv_rate): (i32, i32),
    budget: i64,
    best_luma_skip_rd: i64,
    search: &mut AverageSearch,
) -> Option<i64> {
    use crate::compound_type::Pixels;
    let (width, height) = (BLK_W_B[a.bsize], BLK_H_B[a.bsize]);
    scratch.pred.resize(width * height, 0);
    block.predict(
        transform.env,
        (a.mi_row, a.mi_col),
        a.bsize,
        0,
        &mut scratch.pred,
    );
    let gate = super::transform_gate_level(Some(transform));
    if gate > 0 && best_luma_skip_rd != i64::MAX {
        let (w, h) = transform
            .env
            .pixels_to_frame_edge(a.mi_row, a.mi_col, false)
            .map_or((width, height), |(w, h)| (w.min(width), h.min(height)));
        let sse = compute_sse_plane(
            Pixels::High(&a.src_y[a.off_y..]),
            a.stride,
            Pixels::High(&scratch.pred),
            width,
            a.bd,
            w,
            h,
        );
        let skip_rd = rdcost(a.rdmult, rate + initial_mv_rate, sse << 4);
        let variance =
            crate::partition_pick::perpixel_variance_y(a.src_y, a.off_y, a.stride, a.bsize, a.bd);
        if !check_txfm_eval(
            variance,
            a.qindex,
            a.bsize,
            best_luma_skip_rd,
            skip_rd,
            gate as usize,
            true,
        ) {
            if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((a.mi_row, a.mi_col)) {
                aom_dsp::trace_out!(
                    "[compound-average] bs={} refs={:?} mv={:?} luma_skip={skip_rd} best_luma_skip={best_luma_skip_rd}",
                    a.bsize,
                    block.refs,
                    block.vectors
                );
            }
            if transform.cpu_used >= 3
                && search.records.len() < MAX_COMP_RD_STATS
                && !prune_comp_eval_using_comp_avg_est_rd(&search.top, i64::MAX, budget, 3)
            {
                search.records.push(AverageRecord {
                    initial,
                    residual: None,
                });
            }
            return None;
        }
    }
    let (coeff_rate, dist, skip) = transform.estimate_luma_tx(a, &scratch.pred);
    let skip_rate = a.skip_costs[a.skip_ctx][usize::from(skip)];
    let rate = rate + skip_rate + if skip { 0 } else { coeff_rate };
    let cost = rdcost(a.rdmult, rate + refined_mv_rate, dist);
    let prune_level = match transform.cpu_used {
        1 if transform.env.frame_min_dim() <= 480 => 1,
        1 => 2,
        _ => 3,
    };
    push_comp_avg_est_rd(&mut search.top, cost, prune_level);
    let promising = !prune_comp_eval_using_comp_avg_est_rd(&search.top, cost, budget, prune_level);
    if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((a.mi_row, a.mi_col)) {
        aom_dsp::trace_out!(
            "[compound-average] bs={} refs={:?} mv={:?} rd={cost} luma_dist={dist} coeff_rate={coeff_rate} skip={skip} mv_rate={refined_mv_rate} rate={rate} cutoff={:?} keep={promising}",
            a.bsize,
            block.refs,
            block.vectors,
            search.top
        );
    }
    if promising && transform.cpu_used >= 3 && search.records.len() < MAX_COMP_RD_STATS {
        search.records.push(AverageRecord {
            initial,
            residual: Some((rate, dist)),
        });
    }
    promising.then_some(cost)
}

fn refine_motion(
    args: [&InterLeafArgs<'_>; 2],
    modes: [PredMode; 2],
    init: [(i32, i32); 2],
    bases: [(i32, i32); 2],
) -> Option<[(i32, i32); 2]> {
    let joint = modes == [PredMode::NewMv; 2];
    let first_side = usize::from(!joint && modes[1] == PredMode::NewMv);
    let a = args[0];
    let size = (BLK_W_B[a.bsize], BLK_H_B[a.bsize]);
    let mut second_pred = vec![0; size.0 * size.1];
    crate::inter_me::refine_compound_vectors(init, joint, first_side, |side, vectors| {
        let other = side ^ 1;
        predict_inter_plane(
            args[other].ref_frame,
            0,
            (a.mi_col as usize * 4, a.mi_row as usize * 4),
            size,
            vectors[other],
            (0, 0),
            0,
            a.bd,
            &mut second_pred,
            size.0,
        );
        let motion = args[side].motion_search.as_ref()?;
        Some(motion.model.compound_mv(
            args[side],
            motion,
            vectors[side],
            bases[side],
            &second_pred,
            joint,
        ))
    })
}
