//! Compound skip eligibility, prediction, and the final block RD comparison.

use crate::encode_sb::{LeafWinner, SbEncodeEnv};
use crate::inter_frame::PredictionReferences;

use super::compound::Block;
use crate::partition::PartRdStats;
use crate::partition_pick::{InterSearchCfg, ModeGrid, inter_mv_refs};
use crate::rd::rdcost;
use crate::tx_search::{BLK_H_B, BLK_W_B, MAX_TXSIZE_RECT_LOOKUP};

const NEAREST_NEARESTMV: i32 = 17;

/// `check_skip_mode_enabled` for GOOD video with lookahead. Positive offsets
/// are past references; the skip pair needs one reference on each side.
pub(crate) fn reference_pair(
    offsets: [i32; 8],
    refs: &PredictionReferences<'_>,
) -> Option<[i8; 2]> {
    let past = (1..8)
        .filter(|&r| offsets[r] > 0)
        .min_by_key(|&r| offsets[r])?;
    let future = (1..8)
        .filter(|&r| offsets[r] < 0)
        .max_by_key(|&r| (offsets[r], 8 - r))?;
    let pair = [past.min(future), past.max(future)];
    if offsets[pair[0]].abs_diff(offsets[pair[1]].abs()) > 1
        || pair.iter().any(|&r| refs[r - 1].is_none())
        || pair[0] > 4
        || pair[1] <= 4
    {
        return None;
    }
    Some(pair.map(|r| r as i8))
}

pub(crate) fn is_signaled_at_size(bsize: usize) -> bool {
    BLK_W_B[bsize].min(BLK_H_B[bsize]) >= 8
}

/// The skip arm prices one flag and never searches transform coefficients.
pub(crate) fn pick(
    env: &SbEncodeEnv<'_>,
    cfg: &InterSearchCfg<'_>,
    grid: &ModeGrid,
    pos: (i32, i32),
    bsize: usize,
    partition: usize,
    refs: [i8; 2],
    rate: i32,
    best_cost: i64,
) -> Option<LeafWinner> {
    let mvs = inter_mv_refs(env, cfg, grid, pos, bsize, partition, refs.map(i32::from));
    let block = Block {
        refs,
        vectors: [mvs.stack[0], mvs.comp_stack[0]],
        filter: 0,
    };
    let mut dist = 0;
    let (row, col) = pos;
    let (bw, bh) = (BLK_W_B[bsize], BLK_H_B[bsize]);
    let mut pred = vec![0; bw * bh];
    for plane in 0..if env.monochrome { 1 } else { 3 } {
        block.predict(env, pos, bsize, plane, &mut pred);
        let (stride, height) = if plane == 0 {
            (bw, bh)
        } else {
            (bw >> env.ss_x, bh >> env.ss_y)
        };
        // av1_pixel_diff_dist ignores the padded part of the residual.
        let (w, h) = env
            .pixels_to_frame_edge(row, col, plane > 0)
            .map_or((stride, height), |(w, h)| (w.min(stride), h.min(height)));
        let off = if plane == 0 {
            env.y_off(row, col)
        } else {
            env.uv_off(row, col, bsize)
        };
        let src = [env.src_y, env.src_u, env.src_v][plane];
        let sse = aom_dsp::dist::highbd_sse(&src[off..], env.stride, &pred, stride, w, h);
        dist += super::scale_dist(sse, env.bd);
        if rdcost(env.rdmult, rate, dist) > best_cost {
            return None;
        }
    }
    let tx_size = MAX_TXSIZE_RECT_LOOKUP[bsize];
    Some(LeafWinner {
        tx_size,
        skip_txfm: true,
        skip_mode_second_mv: Some(block.vectors[1]),
        skippable: true,
        inter_tx_size: [tx_size; 16],
        is_inter: true,
        ref_frame0: refs[0],
        ref_frame1: refs[1],
        inter_mode: NEAREST_NEARESTMV,
        mv_row: block.vectors[0].0,
        mv_col: block.vectors[0].1,
        raw_rdstats: PartRdStats {
            rate,
            dist,
            rdcost: rdcost(env.rdmult, rate, dist),
        },
        ..LeafWinner::off_frame_placeholder(bsize)
    })
}
