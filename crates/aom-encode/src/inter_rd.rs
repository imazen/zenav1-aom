//! INTER-ENCODE chunk 2, sub-step 2f: the single-reference inter mode RD arm.
//!
//! C: `av1_rd_pick_inter_mode_sb` (`av1/encoder/rdopt.c` ~6180) →
//! `handle_inter_mode` (`:3063`), reduced to the INTER-ENCODE-ROADMAP §3
//! envelope.
//!
//! The single-reference path evaluates `NEARESTMV`, `NEARMV`, and `GLOBALMV`
//! from the reference stack. GOOD speed 3 also runs `NEWMV` motion estimation
//! and scores the resulting predictors with the uniform transform search.
//!
//! # Distortion convention
//!
//! `set_skip_txfm` (`tx_search.c:245-281`): the skip arm's distortion is
//! `ROUND_POWER_OF_TWO(sse, 2*(bd-8)) << 4` — the same scaling the ported
//! intrabc skip arm uses (`intrabc_search.rs`), so the inter RD is directly
//! comparable against the assembled intra RD at the step-6 competition site.
//! Fast-decode speed 3 weights the combined U/V distortion after scaling,
//! using the per-transform-block normalization of the chroma RD search.

use crate::inter_costs::{
    GLOBALMV, InterModeCosts, NEARESTMV, NEARMV, NEWMV, SingleRefCtx, cost_mv_ref, ref_cost_single,
};
use crate::inter_frame::{PredictionReferences, RefFrame};
use crate::inter_pack::InterMotionSyntax;
use crate::partition_pick::PartitionModeCache;
use crate::rdopt_model::InterModeRdModel;
use crate::rdopt_obmc::{ObmcNeighbors, ObmcPrediction, ObmcSearch};
use aom_dsp::entropy::dv_ref::{WarpSamples, select_samples};
use aom_dsp::inter::warp::WarpedMotionParams;
use std::sync::Arc;

use self::deferred::{DeferredInterSearch, InterModeEstimate};

pub(crate) mod compound;
mod deferred;
pub(crate) mod skip_mode;

pub(crate) type InterRdModels =
    std::sync::Mutex<[InterModeRdModel; aom_dsp::blocksize::BLOCK_SIZES_ALL]>;

/// `SIMPLE_TRANSLATION` (enums.h:398) — the only motion mode the §3 config
/// allows (`switchable_motion_mode = 0`, obmc/warp CLI-disabled).
pub const SIMPLE_TRANSLATION: i32 = 0;

/// Final block motion mode and the syntax ceiling derived from its neighbors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockMotionMode {
    pub(crate) ceiling: u8,
    pub(crate) warp: Option<WarpedMotionParams>,
    pub(crate) use_global_warp: bool,
    pub(crate) skip_interp_filter: bool,
    pub(crate) obmc: Option<Arc<ObmcNeighbors>>,
    pub(crate) compound: Option<CompoundMotion>,
}

impl BlockMotionMode {
    pub(crate) fn symbol(&self) -> i32 {
        if self.warp.is_some() && !self.use_global_warp {
            2
        } else if self.obmc.is_some() {
            1
        } else {
            SIMPLE_TRANSLATION
        }
    }
}

pub(crate) struct MotionModeSearch<'a> {
    pub(crate) ceiling: u8,
    pub(crate) warp_samples: WarpSamples,
    pub(crate) bias: crate::rdopt_single_state::MotionBiasCfg,
    pub(crate) search_warped: bool,
    pub(crate) winner_only: bool,
    pub(crate) obmc: Option<&'a ObmcSearch<'a>>,
}

/// Everything the leaf inter search needs, mirroring
/// [`crate::intrabc_search::IntrabcLeafArgs`]'s shape. The recon planes are NOT
/// here: the inter predictor reads the REFERENCE frame, not the current recon.
pub struct InterLeafArgs<'a> {
    // --- geometry ---
    pub bsize: usize,
    pub mi_row: i32,
    pub mi_col: i32,
    pub mi_rows: i32,
    pub mi_cols: i32,
    pub monochrome: bool,
    pub is_chroma_ref: bool,
    pub ss_x: usize,
    pub ss_y: usize,
    pub bd: u8,

    // --- source pixels (the residual base) ---
    pub stride: usize,
    pub src_y: &'a [u16],
    pub src_u: &'a [u16],
    pub src_v: &'a [u16],
    /// Block origin offsets into the strided source planes.
    pub off_y: usize,
    pub off_uv: usize,

    // --- the reference frame (frame 0's filtered, border-extended recon) ---
    pub ref_frame: &'a RefFrame,
    /// Coded reference name (LAST through ALTREF).
    pub ref_frame_id: i8,

    // --- ref-MV candidates (`find_inter_mv_refs`, already byte-exact vs C) ---
    /// `mode_context` for the inter-mode CDF/cost slices.
    pub mode_context: i32,
    /// `NEARESTMV`'s motion vector (1/8-pel).
    pub nearest_mv: (i32, i32),
    /// `NEARMV`'s motion vector (1/8-pel).
    pub near_mv: (i32, i32),
    /// `GLOBALMV`'s motion vector — identity global motion ⇒ `(0, 0)` in the §3
    /// config (`--enable-global-motion=0`).
    pub global_mv: (i32, i32),
    pub(crate) global_warp: Option<WarpedMotionParams>,
    pub(crate) global_wmtype: u8,
    /// `enable_global_motion` allows GLOBALMV candidates even with identity motion.
    pub enable_global_motion: bool,
    /// `ref_mv_count` from the reference stack scan.
    pub ref_mv_count: i32,
    /// Motion search state and the local dynamic reference list when enabled.
    pub motion_search: Option<InterMotionSearch<'a>>,
    pub(crate) motion_mode: Option<MotionModeSearch<'a>>,
    pub(crate) search_single: bool,
    pub(crate) search_fixed_mv: bool,
    pub(crate) tpl_prune: Option<TplModePrune>,
    pub(crate) compound_pairs: &'a [CompoundPair],

    // --- RD inputs ---
    pub rdmult: i32,
    pub qindex: i32,
    pub reduced_tx_set_used: bool,
    pub costs: &'a InterModeCosts,
    pub skip_costs: &'a [[i32; 2]; 3],
    /// `av1_get_skip_txfm_context(xd)`.
    pub skip_ctx: usize,
    /// MODE_EVAL `txfm_params->skip_txfm_level` for `predict_skip_txfm`
    /// ([`crate::intrabc_search::skip_txfm_level_mode_eval`]).
    pub skip_txfm_level: u32,
    /// `av1_get_intra_inter_context(xd)`.
    pub intra_inter_ctx: i32,
    /// The six `av1_get_pred_context_single_ref_pN` contexts.
    pub single_ref_ctx: SingleRefCtx,
    /// Search-time single/compound symbol cost, excluded from final syntax.
    pub single_comp_mode_rate: i32,

    // --- the switchable interp-filter RATE model (crate::interp_rd) ---
    /// `mode_costs->switchable_interp_costs`.
    pub interp_costs: &'a crate::interp_rd::SwitchableInterpCosts,
    /// `av1_get_pred_context_switchable_interp(xd, 0)` (non-dual: dir 0).
    pub interp_ctx: usize,
    /// `sf->interp_sf.use_more_sharp_interp` (GOOD base: `!boosted`).
    pub use_more_sharp_interp: bool,
    /// `sf->hl_sf.weighted_chroma_distortion`: merge U/V distortion at 15/16.
    pub weighted_chroma_distortion: bool,
    /// The AC dequant `dequant_QTX[1]` (raw, pre `dequant_shift`) — identical
    /// across planes in the §3 zero-delta-q header; the curvefit qstep input.
    pub dequant_ac: i32,
    /// Full transform evaluation after skip prediction declines.
    pub transform_search: Option<InterTransformSearch<'a>>,
}

/// The shared motion predictor state and the reference stack for one leaf.
pub struct InterMotionSearch<'a> {
    pub(crate) model: &'a crate::inter_partition::InterPartitionModel,
    pub(crate) costs: &'a crate::intrabc_search::DvCosts,
    pub(crate) precision: i32,
    pub(crate) stack: [(i32, i32); 4],
    pub(crate) weight: [u16; 4],
    pub(crate) nearest_reference: bool,
}

/// Motion information for the second reference of a regular compound block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompoundMotion {
    pub(crate) second_ref: i8,
    pub(crate) second_mv: (i32, i32),
    pub(crate) second_delta: (i32, i32),
}

pub(crate) struct CompoundPair {
    pub(crate) refs: [i8; 2],
    pub(crate) stack: aom_dsp::entropy::dv_ref::InterMvRefs,
    pub(crate) reference_rate: i32,
    pub(crate) average_rate: i32,
    pub(crate) interp_ctx: usize,
    pub(crate) tpl_prune: Option<TplModePrune>,
    pub(crate) allow_extended_modes: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct TplModePrune {
    pub(crate) best_cost: i64,
    pub(crate) ref_cost: i64,
    pub(crate) includes_last2: bool,
}

impl TplModePrune {
    fn skip(self, mode: crate::rdopt_mv::PredMode, search: &InterTransformSearch<'_>) -> bool {
        use crate::rdopt_mv::PredMode;
        if search.cpu_used < 3 || search.boosted() {
            return self.includes_last2 && self.ref_cost > self.best_cost;
        }
        if mode.have_newmv() {
            return false;
        }
        let factor = if self.includes_last2
            || matches!(mode, PredMode::GlobalMv | PredMode::GlobalGlobalMv)
        {
            4
        } else {
            6
        };
        self.ref_cost > (self.best_cost * factor) >> 2
    }
}

/// Neighbor contexts and quantization state for inter transform search.
pub struct InterTransformSearch<'a> {
    env: &'a crate::encode_sb::SbEncodeEnv<'a>,
    pub(crate) cpu_used: i32,
    update_type: crate::rd::FrameUpdateType,
    above_ectx: &'a [Vec<i8>; 3],
    left_ectx: &'a [[i8; 32]; 3],
    above_tctx: &'a [u8],
    left_tctx: &'a [u8],
    pub(crate) sub8x8_chroma_motion: Option<Sub8x8ChromaMotion>,
    tpl_intra_prune_costs: Option<(i64, i64)>,
    pub(crate) tpl: Option<(&'a crate::tpl_model::TplParams, i32)>,
    tx_type_probs: Option<&'a crate::tx_type_probs::TxTypeTable>,
    inter_rd_models: Option<&'a InterRdModels>,
    cached_prediction: Option<PartitionModeCache>,
}

impl<'a> InterTransformSearch<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        env: &'a crate::encode_sb::SbEncodeEnv<'a>,
        tile: &'a crate::encode_sb::TileCtxState,
        cpu_used: i32,
        update_type: crate::rd::FrameUpdateType,
        sub8x8_chroma_motion: Option<Sub8x8ChromaMotion>,
        tpl_intra_prune_costs: Option<(i64, i64)>,
        tpl: Option<(&'a crate::tpl_model::TplParams, i32)>,
        tx_type_probs: Option<&'a crate::tx_type_probs::TxTypeTable>,
        inter_rd_models: Option<&'a InterRdModels>,
        cached_prediction: Option<PartitionModeCache>,
    ) -> Self {
        Self {
            env,
            cpu_used,
            update_type,
            above_ectx: &tile.above_ectx,
            left_ectx: &tile.left_ectx,
            above_tctx: &tile.above_tctx,
            left_tctx: &tile.left_tctx,
            sub8x8_chroma_motion,
            tpl_intra_prune_costs,
            tpl,
            tx_type_probs,
            inter_rd_models,
            cached_prediction,
        }
    }

    pub(crate) fn boosted(&self) -> bool {
        matches!(
            self.update_type,
            crate::rd::FrameUpdateType::Gf | crate::rd::FrameUpdateType::Arf
        )
    }

    fn cached_compound_newmv(&self, reference: i8) -> bool {
        use crate::rdopt_mv::{PredMode, get_single_mode};
        let Some(PartitionModeCache::Inter { mode, refs }) = self.cached_prediction else {
            return false;
        };
        refs[1] > 0
            && refs.iter().enumerate().any(|(index, &r)| {
                r == reference
                    && PredMode::from_i32(mode).and_then(|mode| get_single_mode(mode, index))
                        == Some(PredMode::NewMv)
            })
    }

    fn allows_single_mode(&self, mode: i32, reference: i8) -> bool {
        match self.cached_prediction {
            None => true,
            Some(PartitionModeCache::Intra(_)) => false,
            Some(PartitionModeCache::Inter { mode: cached, refs }) if refs[1] <= 0 => {
                cached == mode && refs[0] == reference
            }
            Some(PartitionModeCache::Inter { .. }) => self.cached_compound_newmv(reference),
        }
    }

    fn allows_compound_mode(&self, mode: i32, refs: [i8; 2]) -> bool {
        self.cached_prediction.is_none_or(|cached|
            matches!(cached, PartitionModeCache::Inter { mode: m, refs: r } if m == mode && r == refs)
        )
    }

    /// Fixed DCT estimate used by `av1_single_motion_search` to choose between
    /// its two refined MVs. The final inter transform search runs afterward.
    pub(crate) fn estimate_motion_tx_rd(
        &self,
        a: &InterLeafArgs<'_>,
        mv: (i32, i32),
        mv_rate: i32,
    ) -> i64 {
        use crate::tx_search::{BLK_H_B, BLK_W_B};
        let (width, height) = (BLK_W_B[a.bsize], BLK_H_B[a.bsize]);
        let mut pred = vec![0; width * height];
        predict_inter_plane(
            a.ref_frame,
            0,
            (a.mi_col as usize * 4, a.mi_row as usize * 4),
            (width, height),
            mv,
            (0, 0),
            0,
            a.bd,
            &mut pred,
            width,
        );
        let (rate, dist, _) = self.estimate_luma_tx(a, &pred);
        let rd = rdcost(a.rdmult, rate + mv_rate, dist);
        if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((a.mi_row, a.mi_col)) {
            aom_dsp::trace_out!(
                "[motion-tx-estimate] bs={} mv={mv:?} rate={rate} dist={dist} mv_rate={mv_rate} rd={rd}",
                a.bsize
            );
        }
        rd
    }

    /// Fixed DCT luma estimate shared by motion and compound-type search.
    fn estimate_luma_tx(&self, a: &InterLeafArgs<'_>, pred: &[u16]) -> (i32, i64, bool) {
        use crate::tx_search::{BLK_H_B, BLK_W_B, MAX_TXSIZE_RECT_LOOKUP, TXS_H, TXS_W};
        use crate::{QuantKind, QuantParams, XformQuantScratch, xform_quant_into};
        use aom_dsp::entropy::partition::txfm_partition_context;
        use aom_dsp::txb::{TX_PAD_2D, cost_coeffs_txb_scratch, get_tx_type_cost, get_txb_ctx};

        let (width, height) = (BLK_W_B[a.bsize], BLK_H_B[a.bsize]);
        let (visible_width, visible_height) = self
            .env
            .pixels_to_frame_edge(a.mi_row, a.mi_col, false)
            .map(|(w, h)| (w.min(width), h.min(height)))
            .unwrap_or((width, height));
        let tx_size = MAX_TXSIZE_RECT_LOOKUP[a.bsize];
        let (tx_w, tx_h) = (TXS_W[tx_size], TXS_H[tx_size]);
        let row = (a.mi_row & 31) as usize;
        let col = a.mi_col as usize;
        let mut above = [0i8; 32];
        let mut left = [0i8; 32];
        let available = (width / 4).min(self.above_ectx[0].len() - col);
        above[..available].copy_from_slice(&self.above_ectx[0][col..col + available]);
        left[..height / 4].copy_from_slice(&self.left_ectx[0][row..row + height / 4]);

        let qp = QuantParams::from_plane_rows(self.env.rows_y, QuantKind::B, a.bd, false);
        let coeff_costs = self.env.coeff_costs_y.tables(tx_size);
        let mut residual = vec![0; tx_w * tx_h];
        let mut scratch = XformQuantScratch::default();
        scratch.levels.resize(TX_PAD_2D, 0);
        scratch.cost_ctx.resize(32 * 32, 0);
        let (mut rate, mut dist, mut sse) = (0, 0, 0);
        let mut skippable = true;
        for y in (0..visible_height).step_by(tx_h) {
            for x in (0..visible_width).step_by(tx_w) {
                residual.fill(0);
                for r in 0..tx_h.min(visible_height - y) {
                    let src = a.off_y + (y + r) * a.stride + x;
                    let dst = (y + r) * width + x;
                    for c in 0..tx_w.min(visible_width - x) {
                        residual[r * tx_w + c] = a.src_y[src + c] as i16 - pred[dst + c] as i16;
                    }
                }
                if let Some(edge) = self.env.frame_edge_for_block(a.bsize, a.mi_row, a.mi_col) {
                    let (cols, rows) =
                        edge.visible((0, 0), (width, height), (x / 4, y / 4), (tx_w, tx_h));
                    crate::border_pad::fill_residue_outside_frame(
                        &mut residual,
                        tx_w,
                        tx_w,
                        tx_h,
                        cols,
                        rows,
                        0,
                    );
                }
                let tx = xform_quant_into(
                    &residual,
                    tx_size,
                    0,
                    QuantKind::B,
                    &qp,
                    false,
                    &mut scratch,
                );
                let eob = tx.eob as usize;
                let (skip, sign) =
                    get_txb_ctx(a.bsize, tx_size, 0, &above[x / 4..], &left[y / 4..]);
                rate += cost_coeffs_txb_scratch(
                    &scratch.qcoeff,
                    eob,
                    tx_size,
                    0,
                    skip as usize,
                    sign as usize,
                    &coeff_costs,
                    &mut scratch.levels,
                    &mut scratch.cost_ctx,
                );
                if eob != 0 {
                    rate += get_tx_type_cost(
                        self.env.tx_type_costs,
                        0,
                        tx_size,
                        0,
                        true,
                        a.reduced_tx_set_used,
                        false,
                        false,
                        0,
                        0,
                    );
                    skippable = false;
                }
                let (tx_dist, tx_sse) =
                    crate::dist_block_tx_domain(&scratch.coeff, &scratch.dqcoeff, tx_size, a.bd);
                dist += tx_dist;
                sse += tx_sse;
                let context = tx.txb_entropy_ctx as i8;
                above[x / 4..(x + tx_w) / 4].fill(context);
                left[y / 4..(y + tx_h) / 4].fill(context);
            }
        }

        if !skippable {
            let tx_rate = if self.cpu_used < 3 && a.bsize > 0 {
                let ctx = txfm_partition_context(
                    self.above_tctx[col],
                    self.left_tctx[row],
                    a.bsize,
                    tx_size,
                );
                self.env.txfm_partition_costs[ctx][0]
            } else {
                0
            };
            let [no_skip, skip] = a.skip_costs[a.skip_ctx];
            if rdcost(a.rdmult, skip, sse) <= rdcost(a.rdmult, rate + no_skip + tx_rate, dist) {
                rate = 0;
                dist = sse;
                skippable = true;
            } else {
                rate += tx_rate;
            }
        }
        (rate, dist, skippable)
    }

    /// GOOD's `skip_intra_modes_in_interframe` (rdopt.c).
    pub(crate) fn skip_intra(
        &self,
        a: &InterLeafArgs<'_>,
        best: Option<&InterBest>,
        source_variance: u32,
    ) -> bool {
        if source_variance <= 1 {
            return false;
        }
        let min_dim = self.env.frame_min_dim();
        let skipped = best.is_some_and(|mode| mode.skip_txfm);
        let skip_qindex = match self.cpu_used {
            2 => 200,
            3 if !self.boosted() && min_dim < 720 => 255,
            3 if !self.boosted() => 200,
            _ => -1,
        };
        if best.is_some_and(|mode| mode.skip_txfm && mode.mode != NEWMV) && a.qindex <= skip_qindex
        {
            return true;
        }
        let Some((inter_cost, intra_cost)) = self.tpl_intra_prune_costs else {
            return false;
        };
        use crate::tx_search::{MI_SIZE_HIGH_B, MI_SIZE_WIDE_B};
        use aom_dsp::quant::av1_ac_quant_qtx;
        let ac_q = av1_ac_quant_qtx(a.qindex, 0, a.bd);
        let ac_q_max = av1_ac_quant_qtx(255, 0, a.bd);
        crate::inter_intra_prune::skip_intra(
            min_dim > 480,
            [
                f32::from(u8::from(skipped)),
                MI_SIZE_WIDE_B[a.bsize].ilog2() as f32,
                MI_SIZE_HIGH_B[a.bsize].ilog2() as f32,
                intra_cost as f32,
                inter_cost as f32,
                (ac_q_max / ac_q) as f32,
            ],
        )
    }
}

/// The winning single-reference inter candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterBest {
    /// `mbmi->mode` (`NEARESTMV` / `NEARMV` / `GLOBALMV`).
    pub mode: i32,
    /// `mbmi->interp_filters` (non-dual: one filter both directions) — the
    /// SEARCH-time winner of the switchable filter pick. Never coded in the §3
    /// bitstream (the frame filter is non-switchable post-hoc) but stamped on
    /// the neighbour grid: it feeds later blocks'
    /// `av1_get_pred_context_switchable_interp`.
    pub interp_filter: u8,
    /// Motion-mode decision accompanying the reference and MV.
    pub motion_mode: BlockMotionMode,
    /// `mbmi->ref_frame[0]` — always `LAST_FRAME` here.
    pub ref_frame0: i8,
    /// `mbmi->mv[0]`, 1/8-pel.
    pub mv_row: i32,
    pub mv_col: i32,
    /// The `mode_context` the rate was priced against (frozen for the pack).
    pub mode_context: i32,
    /// Dynamic reference and coded motion vector information.
    pub motion: Option<InterMotionSyntax>,
    /// `mbmi->skip_txfm`.
    pub skip_txfm: bool,
    /// The mode search found no nonzero transform coefficients.
    pub skippable: bool,
    /// Luma transform types for a coded residual, in mi raster order.
    pub tx_type_map: Vec<u8>,
    pub(crate) inter_tx_size: [usize; 16],
    /// `rd_stats->rate`, including residual syntax.
    pub rate: i32,
    /// `rd_stats->dist` for the selected residual decision.
    pub dist: i64,
    /// `RDCOST(rdmult, rate, dist)`.
    pub rdcost: i64,
    /// `best_inter_yrd`, used to bound intra luma candidates before chroma search.
    pub(crate) luma_rdcost: i64,
    luma_skip_rd: i64,
    mode_rate: i32,
}

/// `RDCOST` (`av1/encoder/rd.h`): `((rdmult * rate) >> 9) + (dist << 4)` in the
/// port's shared form.
fn rdcost(rdmult: i32, rate: i32, dist: i64) -> i64 {
    crate::rd::rdcost(rdmult, rate, dist)
}

/// Copy the co-located reference block into `dst` — the degenerate zero-MV
/// inter predictor. A full-pel MV of (0,0) makes
/// `av1_enc_build_inter_predictor` a plain block copy: no subpel filter taps
/// and no interior edge extension, so this is exact rather than an
/// approximation of the MC path.
///
/// Reads past the reference CROP are coordinate-clamped (edge replication) —
/// exactly what C's border-extended reference buffer contains there
/// (`aom_extend_frame_borders` replicates edge pixels), so a padded sub-8x8
/// chroma tail or an edge block reads the same values C's MC reads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy_colocated(
    refp: &[u16],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dst: &mut [u16],
    // `dst`'s row stride — the FULL block width, which differs from `w`
    // whenever the block is partly outside the frame.
    dst_stride: usize,
) {
    debug_assert!(ref_w > 0 && ref_h > 0, "empty reference plane");
    for r in 0..h {
        let sy = (y + r).min(ref_h - 1);
        let s = sy * ref_stride;
        let d = r * dst_stride;
        for c in 0..w {
            dst[d + c] = refp[s + (x + c).min(ref_w - 1)];
        }
    }
}

/// Rebuild the single-reference predictor used for both RD and reconstruction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_inter_plane(
    reference: &RefFrame,
    plane: usize,
    origin: (usize, usize),
    size: (usize, usize),
    mv: (i32, i32),
    subsampling: (usize, usize),
    filter: u8,
    bd: u8,
    dst: &mut [u16],
    stride: usize,
) {
    predict_inter_plane_with_warp(
        reference,
        plane,
        origin,
        size,
        mv,
        subsampling,
        filter,
        bd,
        None,
        dst,
        stride,
    );
}

pub(crate) fn predict_inter_plane_with_warp(
    reference: &RefFrame,
    plane: usize,
    origin: (usize, usize),
    size: (usize, usize),
    mv: (i32, i32),
    subsampling: (usize, usize),
    filter: u8,
    bd: u8,
    warp: Option<&WarpedMotionParams>,
    dst: &mut [u16],
    stride: usize,
) {
    use aom_dsp::inter::{build_inter_predictor, scale::ScaleFactors};

    let (pixels, ref_stride, ref_w, ref_h) = match plane {
        0 => (
            &reference.y,
            reference.stride,
            reference.width,
            reference.height,
        ),
        1 => (
            &reference.u,
            reference.stride_uv,
            reference.width_uv,
            reference.height_uv,
        ),
        _ => (
            &reference.v,
            reference.stride_uv,
            reference.width_uv,
            reference.height_uv,
        ),
    };
    if let Some(wm) = warp.filter(|_| size.0.min(size.1) >= 8) {
        use aom_dsp::inter::{
            single_ref_rounds,
            warp::{WarpConvolveParams, highbd_warp_affine, warp_affine},
        };
        let (x, y) = (origin.0 as i32, origin.1 as i32);
        let (width, height) = size;
        let (ss_x, ss_y) = subsampling;
        if bd == 8 {
            warp_affine(
                &wm.wmmat, pixels, ref_w, ref_h, ref_stride, dst, 0, stride, x, y, width, height,
                ss_x, ss_y, wm.alpha, wm.beta, wm.gamma, wm.delta,
            );
        } else {
            let (round_0, round_1) = single_ref_rounds(u32::from(bd));
            highbd_warp_affine(
                &wm.wmmat,
                pixels,
                ref_w,
                ref_h,
                ref_stride,
                dst,
                stride,
                &mut [],
                0,
                x,
                y,
                width,
                height,
                ss_x,
                ss_y,
                u32::from(bd),
                &WarpConvolveParams {
                    round_0,
                    round_1,
                    is_compound: false,
                    do_average: false,
                    use_dist_wtd_comp_avg: false,
                    fwd_offset: 0,
                    bck_offset: 0,
                },
                wm.alpha,
                wm.beta,
                wm.gamma,
                wm.delta,
            );
        }
        return;
    }
    if mv == (0, 0) {
        copy_colocated(
            pixels, ref_stride, ref_w, ref_h, origin.0, origin.1, size.0, size.1, dst, stride,
        );
        return;
    }
    let sf = ScaleFactors::for_frame(ref_w as i32, ref_h as i32, ref_w as i32, ref_h as i32);
    build_inter_predictor(
        pixels,
        ref_stride,
        ref_w,
        ref_h,
        dst,
        0,
        stride,
        origin.0,
        origin.1,
        size.0,
        size.1,
        mv.0,
        mv.1,
        mv.0,
        mv.1,
        subsampling.0,
        subsampling.1,
        usize::from(filter),
        usize::from(filter),
        u32::from(bd),
        &sf,
    );
}

/// Motion of the already coded luma blocks sharing a sub-8x8 chroma block.
#[derive(Clone, Copy, Debug)]
pub struct Sub8x8ChromaMotion {
    neighbors: [(i16, i16, u8, i8); 3],
    cols: u8,
    rows: u8,
}

impl Sub8x8ChromaMotion {
    pub(crate) fn from_neighbors(
        bsize: usize,
        (ss_x, ss_y): (usize, usize),
        cell: impl Fn(i32, i32) -> crate::intrabc_search::DvCell,
    ) -> Option<Self> {
        use crate::tx_search::{MI_SIZE_HIGH_B, MI_SIZE_WIDE_B};

        let cols = 1 + usize::from(MI_SIZE_WIDE_B[bsize] == 1 && ss_x != 0);
        let rows = 1 + usize::from(MI_SIZE_HIGH_B[bsize] == 1 && ss_y != 0);
        if cols * rows == 1 {
            return None;
        }
        let mut neighbors = [(0, 0, 0, 0); 3];
        for (i, neighbor) in neighbors[..cols * rows - 1].iter_mut().enumerate() {
            let row = (i / cols + 1) as i32 - rows as i32;
            let col = (i % cols + 1) as i32 - cols as i32;
            let d = cell(row, col);
            if d.use_intrabc || d.ref_frame0 <= 0 || d.ref_frame1 > 0 {
                return None;
            }
            *neighbor = (d.dv_row, d.dv_col, d.interp_filter, d.ref_frame0);
        }
        Some(Self {
            neighbors,
            cols: cols as u8,
            rows: rows as u8,
        })
    }
}

/// Build a chroma predictor with each covering luma block's motion when all
/// of them use inter prediction. Mixed intra/inter groups use the current MV.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_inter_chroma(
    reference: &RefFrame,
    references: Option<&PredictionReferences<'_>>,
    plane: usize,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    mv: (i32, i32),
    subsampling: (usize, usize),
    filter: u8,
    bd: u8,
    shared: Option<Sub8x8ChromaMotion>,
    warp: Option<&WarpedMotionParams>,
    dst: &mut [u16],
) {
    if let Some(shared) = shared {
        let (cols, rows) = (usize::from(shared.cols), usize::from(shared.rows));
        let count = cols * rows;
        let bw = width / cols;
        let bh = height / rows;
        for i in 0..count {
            let bx = i % cols * bw;
            let by = i / cols * bh;
            let (mv, filter, reference) = if i + 1 == count {
                (mv, filter, reference)
            } else {
                let (row, col, filter, reference_id) = shared.neighbors[i];
                let reference = references
                    .and_then(|refs| refs[(reference_id - 1) as usize])
                    .expect("covering block's reference must be available");
                ((i32::from(row), i32::from(col)), filter, reference)
            };
            predict_inter_plane(
                reference,
                plane,
                (x + bx, y + by),
                (bw, bh),
                mv,
                subsampling,
                filter,
                bd,
                &mut dst[by * width + bx..],
                width,
            );
        }
    } else {
        predict_inter_plane_with_warp(
            reference,
            plane,
            (x, y),
            (width, height),
            mv,
            subsampling,
            filter,
            bd,
            warp,
            dst,
            width,
        );
    }
}

/// Sum of squared error between a strided source region and a tight prediction,
/// clipped to the frame-VISIBLE part of the block (C accumulates distortion
/// only over visible pixels; the invisible tail of an edge block carries no
/// source).
fn sse_visible(
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    pred: &[u16],
    w: usize,
    vis_w: usize,
    vis_h: usize,
) -> i64 {
    let mut acc: i64 = 0;
    for r in 0..vis_h {
        for c in 0..vis_w {
            let d = i32::from(src[src_off + r * src_stride + c]) - i32::from(pred[r * w + c]);
            acc += i64::from(d) * i64::from(d);
        }
    }
    acc
}

/// Residual (src − pred) over the FULL block, invisible tail zero-filled —
/// `av1_subtract_plane`'s shape, which `predict_skip_txfm` consumes. `out` is
/// caller scratch: cleared and re-zeroed to `w*h` so a carried-over buffer
/// holds exactly what a fresh `vec![0; w*h]` would (the invisible tail IS
/// read downstream).
fn residual_full(
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    pred: &[u16],
    w: usize,
    h: usize,
    vis_w: usize,
    vis_h: usize,
    out: &mut Vec<i16>,
) {
    out.clear();
    out.resize(w * h, 0);
    for r in 0..vis_h {
        for c in 0..vis_w {
            out[r * w + c] =
                (i32::from(src[src_off + r * src_stride + c]) - i32::from(pred[r * w + c])) as i16;
        }
    }
}

/// `set_skip_txfm`'s distortion scaling (`tx_search.c:245-281`):
/// `ROUND_POWER_OF_TWO(sse, 2*(bd-8)) << 4`.
fn scale_dist(sse: i64, bd: u8) -> i64 {
    let scaled = if bd > 8 {
        let sh = 2 * (u32::from(bd) - 8);
        (sse + (1 << (sh - 1))) >> sh
    } else {
        sse
    };
    scaled << 4
}

/// Chroma SSE is rounded to the RD domain per transform block at high bit
/// depth. The interpolation model still needs the raw plane total.
fn highbd_chroma_error(
    a: &InterLeafArgs<'_>,
    src: &[u16],
    pred: &[u16],
    pred_stride: usize,
    vis_w: usize,
    vis_h: usize,
) -> (i64, i64) {
    let tx = crate::intra_uv_rd::av1_get_max_uv_txsize(a.bsize, a.ss_x, a.ss_y);
    let tx_w = usize::from(aom_dsp::blocksize::TX_SIZE_WIDE[tx]);
    let tx_h = usize::from(aom_dsp::blocksize::TX_SIZE_HIGH[tx]);
    let mut raw_sse = 0;
    let mut rd_sse = 0;
    for row in (0..vis_h).step_by(tx_h) {
        for col in (0..vis_w).step_by(tx_w) {
            let sse = sse_visible(
                src,
                a.off_uv + row * a.stride + col,
                a.stride,
                &pred[row * pred_stride + col..],
                pred_stride,
                tx_w.min(vis_w - col),
                tx_h.min(vis_h - row),
            );
            raw_sse += sse;
            rd_sse += scale_dist(sse, a.bd);
        }
    }
    (raw_sse, rd_sse)
}

struct ChromaBlock {
    plane_bsize: usize,
    width: usize,
    height: usize,
    vis_w: usize,
    vis_h: usize,
    x: usize,
    y: usize,
}

#[derive(Clone, Copy, Default)]
struct MotionPrediction<'a> {
    warp: Option<&'a WarpedMotionParams>,
    obmc: Option<&'a ObmcPrediction>,
    skip_interp_filter: bool,
    compound: Option<compound::Block>,
    interp_ctx: Option<usize>,
    // Compare a compound filter's luma estimate against both single modes
    // at the same DRL index before evaluating transforms.
    single_model_rd: Option<i64>,
    model_only: bool,
}

impl MotionPrediction<'_> {
    fn from_candidate<'a>(a: &'a InterLeafArgs<'_>, best: &'a InterBest) -> MotionPrediction<'a> {
        MotionPrediction {
            warp: best.motion_mode.warp.as_ref(),
            obmc: a
                .motion_mode
                .as_ref()
                .and_then(|m| m.obmc)
                .filter(|_| best.motion_mode.obmc.is_some())
                .map(ObmcSearch::prediction),
            skip_interp_filter: best.motion_mode.skip_interp_filter,
            compound: best.motion_mode.compound.map(|compound| compound::Block {
                refs: [best.ref_frame0, compound.second_ref],
                vectors: [(best.mv_row, best.mv_col), compound.second_mv],
                filter: best.interp_filter,
            }),
            interp_ctx: None,
            single_model_rd: None,
            model_only: false,
        }
    }

    fn predict_luma(
        self,
        a: &InterLeafArgs<'_>,
        size: (usize, usize),
        mv: (i32, i32),
        filter: u8,
        dst: &mut [u16],
    ) {
        if let Some(compound) = self.compound {
            compound.with_filter(filter).predict(
                a.transform_search
                    .as_ref()
                    .expect("compound transform search")
                    .env,
                (a.mi_row, a.mi_col),
                a.bsize,
                0,
                dst,
            );
            return;
        }
        predict_inter_plane_with_warp(
            a.ref_frame,
            0,
            (a.mi_col as usize * 4, a.mi_row as usize * 4),
            size,
            mv,
            (0, 0),
            filter,
            a.bd,
            self.warp,
            dst,
            size.0,
        );
        self.blend(0, dst, size.0);
    }

    fn blend(self, plane: usize, dst: &mut [u16], stride: usize) {
        if let Some(obmc) = self.obmc {
            obmc.blend(plane, dst, stride);
        }
    }
}

impl ChromaBlock {
    fn from_leaf(a: &InterLeafArgs<'_>, mi_w: usize, mi_h: usize) -> Option<Self> {
        if a.monochrome || !a.is_chroma_ref {
            return None;
        }
        let plane_bsize =
            aom_dsp::entropy::partition::get_plane_block_size(a.bsize, a.ss_x, a.ss_y);
        let width = crate::tx_search::BLK_W_B[plane_bsize];
        let height = crate::tx_search::BLK_H_B[plane_bsize];
        let (vis_w, vis_h, _, _) = crate::tx_search::max_block_units(
            a.mi_cols,
            a.mi_rows,
            a.mi_col,
            a.mi_row,
            mi_w as i32,
            mi_h as i32,
            width,
            height,
            a.ss_x,
            a.ss_y,
        );
        Some(Self {
            plane_bsize,
            width,
            height,
            vis_w: (vis_w * 4).min(width),
            vis_h: (vis_h * 4).min(height),
            x: (((a.mi_col - (a.mi_col & a.ss_x as i32)) as usize) * 4) >> a.ss_x,
            y: (((a.mi_row - (a.mi_row & a.ss_y as i32)) as usize) * 4) >> a.ss_y,
        })
    }

    fn predict(
        &self,
        a: &InterLeafArgs<'_>,
        plane: usize,
        pred: &mut Vec<u16>,
        mv: (i32, i32),
        filter: u8,
        prediction: MotionPrediction<'_>,
    ) {
        pred.resize(self.width * self.height, 0);
        if let Some(compound) = prediction.compound {
            compound.with_filter(filter).predict(
                a.transform_search
                    .as_ref()
                    .expect("compound transform search")
                    .env,
                (a.mi_row, a.mi_col),
                a.bsize,
                plane,
                pred,
            );
            return;
        }
        predict_inter_chroma(
            a.ref_frame,
            a.transform_search
                .as_ref()
                .and_then(|ctx| ctx.env.ref_frame),
            plane,
            (self.x, self.y),
            (self.width, self.height),
            mv,
            (a.ss_x, a.ss_y),
            filter,
            a.bd,
            a.transform_search
                .as_ref()
                .and_then(|ctx| ctx.sub8x8_chroma_motion),
            prediction.warp,
            pred,
        );
        prediction.blend(plane, pred, self.width);
    }
}

/// Rate and distortion from the joint luma/chroma transform decision.
struct InterResidual {
    rate: i32,
    dist: i64,
    sse: i64,
    estimate: Option<InterModeEstimate>,
    luma_rate: i32,
    luma_dist: i64,
    skippable: bool,
    tx_type_map: Vec<u8>,
    inter_tx_size: [usize; 16],
}

#[derive(Clone)]
struct InterLumaRd {
    rate: i32,
    dist: i64,
    sse: i64,
    skip_txfm: bool,
    inter_tx_size: [usize; 16],
    tx_type_map: Vec<u8>,
}

// tx_search.c stores the eight most recent successful luma searches for
// MODE_EVAL. The remaining budget is tested again when a result is reused.
type LumaRdRecord = std::collections::VecDeque<(u32, InterLumaRd)>;

enum TransformRejection {
    InvalidLuma,
    OutsideBudget,
}

/// GOOD coefficient-optimization distortion threshold during mode evaluation.
pub(crate) fn good_mode_coeff_threshold(cpu_used: i32, update: crate::rd::FrameUpdateType) -> u32 {
    use crate::rd::FrameUpdateType::{Arf, Gf, IntnlArf};
    let boosted = matches!(update, Gf | Arf);
    let boosted_or_internal = boosted || update == IntnlArf;
    match cpu_used {
        1 if boosted => 1728,
        1 => 864,
        2 if boosted_or_internal => 864,
        2 => 432,
        _ if boosted_or_internal => 142,
        _ => 86,
    }
}

/// Choose luma transforms and compare coding the residual with skipping it.
#[allow(clippy::too_many_arguments)]
fn search_inter_transform(
    a: &InterLeafArgs<'_>,
    ctx: &InterTransformSearch<'_>,
    pred_y: &[u16],
    residual: &[i16],
    chroma: Option<&ChromaBlock>,
    mv: (i32, i32),
    filter: u8,
    prediction: MotionPrediction<'_>,
    luma_skip_sse: Option<i64>,
    mode_rate: i32,
    best_rd: i64,
    refine_winner: bool,
    mut luma_record: Option<&mut LumaRdRecord>,
    tx_no_split_rd: &mut [[i64; 4]; 4],
) -> Result<InterResidual, TransformRejection> {
    use crate::tx_search::{BLK_W_B, MAX_TXSIZE_RECT_LOOKUP, MI_SIZE_HIGH_B, MI_SIZE_WIDE_B};
    use crate::var_tx::{
        InterUvEnv, VarTxEnv, pick_recursive_tx_size_type_yrd_with_history,
        search_uniform_inter_tx, txfm_uvrd_inter,
    };

    let env = ctx.env;
    let col = a.mi_col as usize;
    let row = (a.mi_row & 31) as usize;
    let bw = BLK_W_B[a.bsize];
    let mi_w = MI_SIZE_WIDE_B[a.bsize];
    let mi_h = MI_SIZE_HIGH_B[a.bsize];
    let skip_cost = a.skip_costs[a.skip_ctx];
    let min_skip_rate = skip_cost[0].min(skip_cost[1]);
    if rdcost(a.rdmult, mode_rate + min_skip_rate, 0) > best_rd {
        return Err(TransformRejection::InvalidLuma);
    }
    let luma_budget = if best_rd == i64::MAX {
        i64::MAX
    } else {
        best_rd - rdcost(a.rdmult, mode_rate, 0)
    };
    // GOOD mode thresholds for default, mode and winner evaluation.
    let boosted = ctx.boosted();
    let coeff_opt_dist_threshold = if refine_winner {
        u32::MAX
    } else {
        good_mode_coeff_threshold(ctx.cpu_used, ctx.update_type)
    };
    let adaptive_txb_search_level = if ctx.cpu_used == 3 && !boosted { 3 } else { 2 };
    let use_transform_domain_distortion = if refine_winner {
        0
    } else if boosted && ctx.cpu_used < 3 {
        1
    } else {
        2
    };
    let tx_domain_dist_threshold = 22026;
    let prune_2d_txfm_mode = if refine_winner {
        0
    } else if ctx.cpu_used == 3 {
        3
    } else {
        2
    };
    let prune_tx_type_using_stats = u8::from(ctx.cpu_used >= 2 && env.frame_min_dim() >= 480);
    let search_tx_sizes = ctx.cpu_used <= 2 || refine_winner;
    let search = VarTxEnv {
        pixels_to_frame_edge: env.pixels_to_frame_edge(a.mi_row, a.mi_col, false),
        update_type: ctx.update_type,
        tx_type_probs: ctx.tx_type_probs,
        bsize: a.bsize,
        max_blocks_wide: mi_w.min((a.mi_cols - a.mi_col) as usize),
        max_blocks_high: mi_h.min((a.mi_rows - a.mi_row) as usize),
        residual,
        residual_stride: bw,
        pred: pred_y,
        pred_stride: bw,
        src: a.src_y,
        src_off: a.off_y,
        src_stride: a.stride,
        lossless: false,
        reduced_tx_set_used: a.reduced_tx_set_used,
        enable_flip_idtx: true,
        use_inter_dct_only: false,
        bd: a.bd,
        rows: env.rows_y,
        rdmult: a.rdmult,
        coeff_costs: env.coeff_costs_y,
        tx_type_costs: env.tx_type_costs,
        qm_level: None,
        txfm_partition_cost: &env.txfm_partition_costs,
        skip_txfm_cost: skip_cost,
        above_ctx: &ctx.above_ectx[0][col..],
        left_ctx: &ctx.left_ectx[0][row..],
        tx_above: &ctx.above_tctx[col..],
        tx_left: &ctx.left_tctx[row..],
        sharpness: env.sharpness,
        iq_tuning: false,
        coeff_opt_dist_threshold,
        adaptive_txb_search_level,
        txb_split_cap: true,
        ml_tx_split_thresh: 4000,
        prune_2d: prune_2d_txfm_mode != 0,
        init_depth: 1,
        use_transform_domain_distortion,
        tx_domain_dist_threshold,
        predict_dc_level: 0,
        prune_2d_txfm_mode,
        skip_tx_search: true,
        prune_tx_type_using_stats,
        prune_tx_type_est_rd: false,
    };
    let hash = luma_record
        .as_ref()
        .filter(|_| {
            ctx.cpu_used >= 2
                && a.mi_row + (mi_h as i32) < env.tile_row_end
                && a.mi_col + (mi_w as i32) < env.tile_col_end
        })
        .map(|_| {
            static CRC: std::sync::OnceLock<crate::intrabc_search::Crc32c> =
                std::sync::OnceLock::new();
            (CRC.get_or_init(crate::intrabc_search::Crc32c::new)
                .value_i16(residual)
                << 5)
                + a.bsize as u32
        });
    let cached = hash.filter(|_| luma_budget != i64::MAX).and_then(|hash| {
        luma_record
            .as_ref()?
            .iter()
            .find_map(|(key, entry)| (*key == hash).then_some(entry))
    });
    let tx_size = MAX_TXSIZE_RECT_LOOKUP[a.bsize];
    let y = if let Some(cached) = cached {
        cached.clone()
    } else {
        let header_rd = rdcost(a.rdmult, min_skip_rate, 0);
        let y = if let Some(sse) = luma_skip_sse {
            // `set_skip_txfm` predicts zero luma coefficients. A chroma residual
            // can still win, in which case every luma TXB codes its skip symbol.
            let (skip_ctx, _) =
                aom_dsp::txb::get_txb_ctx(a.bsize, tx_size, 0, search.above_ctx, search.left_ctx);
            let zero_rate = search.coeff_costs.tables(tx_size).txb_skip[skip_ctx as usize * 2 + 1];
            let num_txbs = (mi_w / crate::var_tx::TX_SIZE_WIDE_UNIT[tx_size])
                * (mi_h / crate::var_tx::TX_SIZE_HIGH_UNIT[tx_size]);
            let dist = scale_dist(sse, a.bd);
            crate::var_tx::VarTxResult {
                valid: true,
                rate: zero_rate * num_txbs as i32,
                dist,
                sse: dist,
                skip_txfm: true,
                inter_tx_size: [tx_size; 16],
                tx_size,
                leaves: Vec::new(),
            }
        } else if search_tx_sizes {
            // GOOD keeps up to four no-split costs per top-level transform
            // at speed 1, then three at speeds 2 and 3.
            let history = match ctx.cpu_used {
                1 => Some((tx_no_split_rd, 4)),
                2 | 3 => Some((tx_no_split_rd, 3)),
                _ => None,
            };
            pick_recursive_tx_size_type_yrd_with_history(&search, luma_budget, history)
        } else {
            search_uniform_inter_tx(&search, tx_size, header_rd, luma_budget)
        };
        if !y.valid {
            return Err(TransformRejection::InvalidLuma);
        }

        let y = InterLumaRd {
            rate: y.rate,
            dist: y.dist,
            sse: y.sse,
            skip_txfm: y.skip_txfm,
            inter_tx_size: y.inter_tx_size,
            tx_type_map: crate::var_tx::inter_tx_type_map(a.bsize, &y.leaves),
        };
        if let (Some(hash), Some(record)) = (hash, luma_record.take()) {
            if record.len() == 8 {
                record.pop_front();
            }
            record.push_back((hash, y.clone()));
        }
        y
    };

    let luma_rd = rdcost(a.rdmult, mode_rate + y.rate + skip_cost[0], y.dist).min(rdcost(
        a.rdmult,
        mode_rate + skip_cost[1],
        y.sse,
    ));
    if luma_rd > best_rd {
        return Err(TransformRejection::OutsideBudget);
    }
    let chroma_budget = if ctx.cpu_used < 3 || best_rd == i64::MAX {
        best_rd
    } else {
        best_rd - luma_rd
    };
    let tx_type_map = y.tx_type_map;
    let (uv_rate, uv_dist, uv_sse, uv_skip) = if let Some(chroma) = chroma {
        let mut pred_u = Vec::new();
        let mut pred_v = Vec::new();
        chroma.predict(a, 1, &mut pred_u, mv, filter, prediction);
        chroma.predict(a, 2, &mut pred_v, mv, filter, prediction);
        let col = col >> a.ss_x;
        let row = row >> a.ss_y;
        let uv = txfm_uvrd_inter(
            &InterUvEnv {
                refine_plane_budget: ctx.cpu_used == 3,
                pixels_to_frame_edge: env.pixels_to_frame_edge(a.mi_row, a.mi_col, true),
                use_chroma_trellis_rd_mult: env.use_chroma_trellis_rd_mult,
                plane_bsize: chroma.plane_bsize,
                uv_tx_size: crate::intra_uv_rd::av1_get_max_uv_txsize(a.bsize, a.ss_x, a.ss_y),
                max_blocks_wide: chroma.vis_w / 4,
                max_blocks_high: chroma.vis_h / 4,
                ss_x: a.ss_x,
                ss_y: a.ss_y,
                pred: [&pred_u, &pred_v],
                pred_stride: chroma.width,
                src: [a.src_u, a.src_v],
                src_off: a.off_uv,
                src_stride: a.stride,
                tx_type_map: &tx_type_map,
                tx_type_map_stride: mi_w,
                rows: [env.rows_u, env.rows_v],
                coeff_costs: env.coeff_costs_uv,
                tx_type_costs: env.tx_type_costs,
                above_ctx: [&ctx.above_ectx[1][col..], &ctx.above_ectx[2][col..]],
                left_ctx: [&ctx.left_ectx[1][row..], &ctx.left_ectx[2][row..]],
                lossless: false,
                reduced_tx_set_used: a.reduced_tx_set_used,
                enable_flip_idtx: true,
                use_inter_dct_only: false,
                bd: a.bd,
                rdmult: a.rdmult,
                sharpness: env.sharpness,
                iq_tuning: false,
                coeff_opt_dist_threshold,
                adaptive_txb_search_level,
                qm_level: [None; 2],
                use_transform_domain_distortion,
                tx_domain_dist_threshold,
                predict_dc_level: 0,
                prune_2d_txfm_mode,
                skip_tx_search: true,
                prune_tx_type_using_stats,
                prune_tx_type_est_rd: false,
            },
            chroma_budget,
        )
        .ok_or(TransformRejection::OutsideBudget)?;
        (uv.rate, uv.dist, uv.sse, uv.skip_txfm)
    } else {
        (0, 0, 0, true)
    };
    let weight = |d| {
        if a.weighted_chroma_distortion {
            d * 15 / 16
        } else {
            d
        }
    };
    if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((a.mi_row, a.mi_col)) {
        aom_dsp::trace_out!(
            "[inter-tx] mi({},{}) bs={} mv={mv:?} y=({},{},{},{}) uv=({uv_rate},{uv_dist},{uv_sse},{uv_skip}) skip={skip_cost:?}",
            a.mi_row,
            a.mi_col,
            a.bsize,
            y.rate,
            y.dist,
            y.sse,
            y.skip_txfm,
        );
    }
    let skip_dist = y.sse + weight(uv_sse);
    let skip_rd = rdcost(a.rdmult, skip_cost[1], skip_dist);
    let coeff_rate = y.rate.saturating_add(uv_rate).saturating_add(skip_cost[0]);
    let coeff_dist = y.dist + weight(uv_dist);
    let coeff_rd = rdcost(a.rdmult, coeff_rate, coeff_dist);
    let all_zero = y.skip_txfm && uv_skip;
    let prefer_skip = if refine_winner {
        coeff_rd > skip_rd
    } else {
        all_zero || coeff_rd >= skip_rd
    };
    Ok(if prefer_skip {
        InterResidual {
            rate: skip_cost[1],
            dist: skip_dist,
            sse: skip_dist,
            estimate: None,
            // av1_txfm_search clears the luma coefficient rate for a
            // skip winner. The luma gate reads the merged transform
            // stats' original skip flag when it prices the skip symbol.
            luma_rate: skip_cost[usize::from(all_zero)],
            luma_dist: y.sse,
            skippable: all_zero,
            tx_type_map: Vec::new(),
            inter_tx_size: [tx_size; 16],
        }
    } else {
        InterResidual {
            rate: coeff_rate,
            dist: coeff_dist,
            sse: skip_dist,
            estimate: None,
            luma_rate: y.rate + skip_cost[0],
            luma_dist: y.dist,
            skippable: all_zero,
            // WINNER_MODE_EVAL can charge the cheaper coefficient syntax
            // even when output will skip every transform because EOB is zero.
            tx_type_map: if all_zero { Vec::new() } else { tx_type_map },
            inter_tx_size: y.inter_tx_size,
        }
    })
}

thread_local! {
    /// Per-call scratch for [`rd_pick_inter_mode_sb`], pooled per thread like
    /// `XQ_POOL_*`/`RESIDUAL_POOL_*` in `encode_intra` (the call sites are two
    /// deep inside the recursive partition walk — a threaded parameter would
    /// need `&mut` through `rd_pick` and `partition_pick`). Per-thread keeps
    /// this zero-contention under any future tile threading; each buffer is
    /// small (≤ 64×64 samples ≈ 8 KiB) so the threads×mem product stays
    /// trivial. `pred`/`cpred` are only ever READ in the region the copy
    /// writes, so they need no re-zero; `residual` is re-zeroed per call (the
    /// invisible tail is consumed).
    static IRD_SCRATCH: core::cell::RefCell<IrdScratch> = const {
        core::cell::RefCell::new(IrdScratch {
            pred: Vec::new(),
            cpred: Vec::new(),
            residual: Vec::new(),
            luma_record: LumaRdRecord::new(),
            tx_no_split_rd: [[i64::MAX; 4]; 4],
            modelled_rd: i64::MAX,
            luma_skip_rd: i64::MAX,
            deferred: None,
        })
    };
}

struct IrdScratch {
    pred: Vec<u16>,
    cpred: Vec<u16>,
    residual: Vec<i16>,
    luma_record: LumaRdRecord,
    tx_no_split_rd: [[i64; 4]; 4],
    modelled_rd: i64,
    luma_skip_rd: i64,
    deferred: Option<DeferredInterSearch>,
}

impl IrdScratch {
    fn remember_estimate(&mut self, candidate: &InterBest, estimate: Option<InterModeEstimate>) {
        if let Some((search, estimate)) = self.deferred.as_mut().zip(estimate) {
            search.candidates.push((candidate.clone(), estimate));
        }
    }
}

/// `av1_rd_pick_inter_mode_sb` for the single-reference low-delay P path.
/// Returns the best candidate within the caller's RD budget.
pub fn rd_pick_inter_mode_sb(a: &InterLeafArgs, best_rd_in: i64) -> Option<InterBest> {
    rd_pick_inter_modes(std::slice::from_ref(a), best_rd_in).0
}

pub(crate) fn rd_pick_inter_modes(
    candidates: &[InterLeafArgs<'_>],
    best_rd_in: i64,
) -> (Option<InterBest>, i64) {
    let mut luma_gate = i64::MAX;
    let best = IRD_SCRATCH.with(|c| {
        rd_pick_inter_mode_sb_inner(candidates, best_rd_in, &mut c.borrow_mut(), &mut luma_gate)
    });
    (best, luma_gate)
}

#[derive(Clone, Copy)]
struct InterModeTrial {
    mode: i32,
    mv: (i32, i32),
    mv_rate: i32,
    motion: Option<InterMotionSyntax>,
}

#[derive(Clone, Copy)]
enum MotionModeTrial {
    Translation,
    Obmc(u8),
    Warped,
}

fn evaluate_mode_trial(
    a: &InterLeafArgs<'_>,
    scratch: &mut IrdScratch,
    mut trial: InterModeTrial,
    budget: i64,
    best_skip_rd: i64,
    motion: MotionModeTrial,
    tested_filter: &mut Option<u8>,
) -> Option<(InterBest, i64)> {
    let global_warp = a.global_warp.filter(|_| trial.mode == GLOBALMV);
    let fixed_global_filter = trial.mode == GLOBALMV
        && a.global_wmtype != crate::global_motion::TRANSLATION
        && crate::tx_search::MI_SIZE_WIDE_B[a.bsize].min(crate::tx_search::MI_SIZE_HIGH_B[a.bsize])
            >= 2;
    let ceiling = if global_warp.is_some() {
        0
    } else {
        a.motion_mode.as_ref().map_or(0, |choice| choice.ceiling)
    };
    let warp = if matches!(motion, MotionModeTrial::Warped) {
        let choice = a
            .motion_mode
            .as_ref()
            .filter(|choice| choice.search_warped)?;
        let mut warp = fit_local_warp(a, choice.warp_samples, trial.mv)?;
        if let (NEWMV, Some(ms), Some(mut syntax)) = (trial.mode, &a.motion_search, trial.motion) {
            let reference_mv = (trial.mv.0 - syntax.delta.0, trial.mv.1 - syntax.delta.1);
            (trial.mv, warp) = refine_local_warp(
                a,
                ms,
                choice.warp_samples,
                trial.mv,
                reference_mv,
                warp,
                &mut scratch.pred,
            );
            if trial.mv == reference_mv {
                return None;
            }
            syntax.delta = (trial.mv.0 - reference_mv.0, trial.mv.1 - reference_mv.1);
            trial.motion = Some(syntax);
            trial.mv_rate = crate::inter_me::mv_bit_cost(
                trial.mv,
                reference_mv,
                &ms.costs.joint_mv,
                &ms.costs.dv_costs[0],
                &ms.costs.dv_costs[1],
                crate::inter_me::MV_COST_WEIGHT,
            );
        }
        Some(warp)
    } else {
        global_warp
    };
    let (obmc, fixed_filter) = if let MotionModeTrial::Obmc(filter) = motion {
        let obmc = a.motion_mode.as_ref()?.obmc?;
        if let (NEWMV, Some(ms), Some(mut syntax)) = (trial.mode, &a.motion_search, trial.motion) {
            let reference_mv = (trial.mv.0 - syntax.delta.0, trial.mv.1 - syntax.delta.1);
            (trial.mv, trial.mv_rate) = ms.model.obmc_mv(
                a,
                ms,
                trial.mv,
                reference_mv,
                obmc.target(&a.src_y[a.off_y..], a.stride),
            );
            if trial.mv == reference_mv {
                return None;
            }
            syntax.delta = (trial.mv.0 - reference_mv.0, trial.mv.1 - reference_mv.1);
            trial.motion = Some(syntax);
        }
        (Some(obmc), Some(filter))
    } else {
        (None, None)
    };
    let motion_mode = BlockMotionMode {
        ceiling,
        warp,
        use_global_warp: global_warp.is_some(),
        skip_interp_filter: fixed_global_filter || warp.is_some(),
        obmc: obmc.map(|search| Arc::clone(&search.neighbors)),
        compound: None,
    };
    let rate = ref_cost_single(
        a.costs,
        a.intra_inter_ctx,
        &a.single_ref_ctx,
        a.ref_frame_id,
    ) + a.single_comp_mode_rate
        + cost_mv_ref(a.costs, trial.mode, a.mode_context)
        + trial.mv_rate
        + trial.motion.map_or(0, |m| m.drl_rate(trial.mode, a.costs))
        + motion_mode_rate(a, &motion_mode);
    let (interp_filter, interp_rate, residual, skip_rd) = evaluate_inter_prediction(
        a,
        scratch,
        trial.mv,
        rate,
        budget,
        best_skip_rd,
        MotionPrediction {
            warp: warp.as_ref(),
            obmc: obmc.map(ObmcSearch::prediction),
            skip_interp_filter: motion_mode.skip_interp_filter,
            model_only: trial.mode == NEWMV && trial.motion.is_some_and(|m| m.delta == (0, 0)),
            ..Default::default()
        },
        FilterTrial::Search(fixed_filter),
        tested_filter,
    )?;
    let mode_rate = rate + interp_rate;
    let (rate, dist, luma_rdcost) =
        motion_residual_cost(a, &motion_mode, trial.mode, mode_rate, &residual);
    if aom_dsp::trace_focus!(aom_dsp::trace::Focus::Part) == Some((a.mi_row, a.mi_col)) {
        aom_dsp::trace_out!(
            "[inter-mode] bs={} ref={} mode={} motion={} mv={:?} skip={} rd={} rate={rate} dist={dist} raw={mode_rate} mv_rate={} budget={budget}",
            a.bsize,
            a.ref_frame_id,
            trial.mode,
            motion_mode.symbol(),
            trial.mv,
            residual.tx_type_map.is_empty(),
            rdcost(a.rdmult, rate, dist),
            trial.mv_rate,
        );
    }
    let result = InterBest {
        mode: trial.mode,
        interp_filter,
        motion_mode,
        ref_frame0: a.ref_frame_id,
        mv_row: trial.mv.0,
        mv_col: trial.mv.1,
        mode_context: a.mode_context,
        motion: trial.motion,
        skip_txfm: residual.estimate.is_none() && residual.tx_type_map.is_empty(),
        skippable: residual.skippable,
        tx_type_map: residual.tx_type_map,
        inter_tx_size: residual.inter_tx_size,
        rate,
        dist,
        rdcost: rdcost(a.rdmult, rate, dist),
        mode_rate,
        luma_rdcost,
        luma_skip_rd: scratch.luma_skip_rd,
    };
    scratch.remember_estimate(&result, residual.estimate);
    Some((result, skip_rd))
}

#[derive(Clone, Copy)]
struct MotionModeCandidate<'a, 'data> {
    a: &'a InterLeafArgs<'data>,
    trial: InterModeTrial,
    interp_filter: u8,
    rd: i64,
}

fn keep_motion_candidate<'a, 'data>(
    top: &mut [Option<MotionModeCandidate<'a, 'data>>; 3],
    candidate: MotionModeCandidate<'a, 'data>,
) {
    // A mode has one candidate after comparing its DRL indices.
    if let Some(index) = top.iter().position(|entry| {
        entry.is_some_and(|entry| {
            entry.a.ref_frame_id == candidate.a.ref_frame_id
                && entry.trial.mode == candidate.trial.mode
        })
    }) {
        if top[index].is_some_and(|entry| entry.rd <= candidate.rd) {
            return;
        }
        top[index..].rotate_left(1);
        top[2] = None;
    }
    if let Some(index) = top
        .iter()
        .position(|entry| entry.is_none_or(|entry| candidate.rd < entry.rd))
    {
        top[index..].rotate_right(1);
        top[index] = Some(candidate);
    }
}

fn evaluate_motion_modes(
    a: &InterLeafArgs<'_>,
    scratch: &mut IrdScratch,
    trial: InterModeTrial,
    filter: Option<u8>,
    mut budget: i64,
    mut skip_rd: i64,
) -> Option<(InterBest, i64)> {
    if trial.mode == GLOBALMV && a.global_warp.is_some()
        || a.transform_search
            .as_ref()
            .is_some_and(|search| search.cached_compound_newmv(a.ref_frame_id))
    {
        return None;
    }
    let choice = a.motion_mode.as_ref()?;
    let obmc = filter
        .filter(|_| choice.obmc.is_some())
        .map(MotionModeTrial::Obmc);
    let warp = choice.search_warped.then_some(MotionModeTrial::Warped);
    let mut best = None;
    for motion in obmc.into_iter().chain(warp) {
        if let Some((result, candidate_skip_rd)) =
            evaluate_mode_trial(a, scratch, trial, budget, skip_rd, motion, &mut None)
        {
            if result.rdcost < budget {
                budget = result.rdcost;
                skip_rd = candidate_skip_rd;
                best = Some((result, skip_rd));
            }
        }
    }
    best
}

fn prune_zero_motion(a: &InterLeafArgs<'_>, pred: &mut Vec<u16>, newmv_sse: &[u32; 8]) -> bool {
    use crate::rdopt_sse::{NO_SINGLE_SSE, prune_zero_mv_with_sse};
    if a.global_wmtype != crate::global_motion::IDENTITY
        || newmv_sse[a.ref_frame_id as usize] == NO_SINGLE_SSE
        || a.transform_search
            .as_ref()
            .is_none_or(|ctx| ctx.cpu_used < 3)
    {
        return false;
    }
    let size = (
        crate::tx_search::BLK_W_B[a.bsize],
        crate::tx_search::BLK_H_B[a.bsize],
    );
    pred.resize(size.0 * size.1, 0);
    predict_inter_plane(
        a.ref_frame,
        0,
        (a.mi_col as usize * 4, a.mi_row as usize * 4),
        size,
        (0, 0),
        (0, 0),
        0,
        a.bd,
        pred,
        size.0,
    );
    let (_, zero_sse) = aom_dsp::dist::highbd_variance(
        &a.src_y[a.off_y..],
        a.stride,
        pred,
        size.0,
        size.0,
        size.1,
        a.bd,
    );
    prune_zero_mv_with_sse(
        [i32::from(a.ref_frame_id), -1],
        &[0; 8],
        newmv_sse,
        &[zero_sse],
        1,
    )
}

/// Luma-only curve fit used to screen DRL indices before transform search.
fn simple_translation_rd(
    a: &InterLeafArgs<'_>,
    pred: &mut Vec<u16>,
    mv: (i32, i32),
    mode_rate: i32,
    prediction: MotionPrediction<'_>,
) -> i64 {
    use crate::tx_search::{BLK_H_B, BLK_W_B};
    let (bw, bh) = (BLK_W_B[a.bsize], BLK_H_B[a.bsize]);
    let (width, height) = a
        .transform_search
        .as_ref()
        .and_then(|ctx| ctx.env.pixels_to_frame_edge(a.mi_row, a.mi_col, false))
        .unwrap_or((
            (a.mi_cols - a.mi_col) as usize * 4,
            (a.mi_rows - a.mi_row) as usize * 4,
        ));
    let (width, height) = (width.min(bw), height.min(bh));
    pred.resize(bw * bh, 0);
    prediction.predict_luma(a, (bw, bh), mv, 0, pred);
    let sse = sse_visible(a.src_y, a.off_y, a.stride, pred, bw, width, height);
    let (rate, dist) = crate::interp_rd::model_rd_with_curvfit(
        a.bsize,
        scale_dist(sse, a.bd) >> 4,
        (width * height) as i32,
        a.dequant_ac,
        a.bd,
        a.rdmult,
    );
    rdcost(a.rdmult, mode_rate.saturating_add(rate), dist)
}

fn translation_indices(
    estimates: [Option<i64>; 3],
    best_rd: i64,
    threshold: f64,
) -> crate::rdopt_mv::IdxMask {
    let best = estimates.into_iter().flatten().min().unwrap_or(i64::MAX);
    let mut mask = crate::rdopt_mv::IdxMask::EMPTY;
    for (index, rd) in estimates.into_iter().enumerate() {
        if rd.is_some_and(|rd| {
            (rd as f64) / (best as f64) < threshold && (rd as f64) / (best_rd as f64) < 5.0
        }) {
            mask.set(index);
        }
    }
    mask
}

fn rd_pick_inter_mode_sb_inner<'a>(
    candidates: &'a [InterLeafArgs<'_>],
    best_rd_in: i64,
    scratch: &mut IrdScratch,
    luma_gate: &mut i64,
) -> Option<InterBest> {
    use crate::rdopt_mv::{PredMode, REF_CAT_LEVEL};
    use crate::rdopt_single_state::{SingleStates, inter_offset};

    scratch.luma_record.clear();
    scratch.tx_no_split_rd.fill([i64::MAX; 4]);
    scratch.deferred = candidates
        .first()
        .and_then(|a| {
            let models = a.transform_search.as_ref()?.inter_rd_models?;
            Some(
                models
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)[a.bsize],
            )
        })
        .filter(|model| model.ready)
        .map(|model| DeferredInterSearch {
            model,
            best_estimate: i64::MAX,
            candidates: Vec::new(),
        });
    let mut best: Option<InterBest> = None;
    let mut best_skip_rd = i64::MAX;
    let mut motion_candidates = [None; 3];
    let mut newmv_sse = [crate::rdopt_sse::NO_SINGLE_SSE; 8];
    let mut single_newmv = [[None; 8]; 3];
    let mut single_rd = [i64::MAX; 8];
    let mut single_modes = [None; 8];
    let mut single_stats = [[None; 8]; 4];
    let mut single_model_rd = [[[i64::MAX; 8]; 3]; 4];
    let mut try_mode = |a: &'a InterLeafArgs<'_>,
                        trial: InterModeTrial,
                        sse: Option<&[u32; 8]>,
                        scratch: &mut IrdScratch,
                        best: &mut Option<InterBest>| {
        let InterModeTrial { mode, mv, .. } = trial;
        if a.motion_search.is_none() && mv != (0, 0) {
            return;
        }
        let mode_kind = PredMode::from_i32(mode).expect("single inter mode");
        let stats = (!a.compound_pairs.is_empty()).then(|| {
            single_stats[inter_offset(mode_kind)][a.ref_frame_id as usize]
                .get_or_insert((i64::MAX, i64::MAX))
        });
        let budget = best.as_ref().map_or(best_rd_in, |w| w.rdcost);
        if budget != i64::MAX
            && a.tpl_prune
                .zip(a.transform_search.as_ref())
                .is_some_and(|(prune, search)| prune.skip(mode_kind, search))
        {
            return;
        }
        if sse.is_some_and(|sse| prune_zero_motion(a, &mut scratch.pred, sse)) {
            return;
        }
        let winner_only = a
            .motion_mode
            .as_ref()
            .is_some_and(|choice| choice.winner_only);
        let mut interp_filter = None;
        scratch.modelled_rd = i64::MAX;
        let translation = evaluate_mode_trial(
            a,
            scratch,
            trial,
            budget,
            best_skip_rd,
            MotionModeTrial::Translation,
            &mut interp_filter,
        );
        if let Some((simple, modelled)) = stats {
            *simple = (*simple).min(translation.as_ref().map_or(i64::MAX, |(w, _)| w.rdcost));
            *modelled = (*modelled).min(scratch.modelled_rd);
            let index = trial.motion.map_or(0, |syntax| syntax.ref_idx as usize);
            single_model_rd[inter_offset(mode_kind)][index][a.ref_frame_id as usize] =
                scratch.modelled_rd;
        }
        if let Some((result, skip_rd)) = translation {
            if !a.compound_pairs.is_empty() {
                crate::rdopt_skip::update_best_single_mode(
                    &mut single_rd,
                    &mut single_modes,
                    mode_kind,
                    i32::from(a.ref_frame_id),
                    result.rdcost,
                );
            }
            if winner_only {
                keep_motion_candidate(
                    &mut motion_candidates,
                    MotionModeCandidate {
                        a,
                        trial,
                        interp_filter: result.interp_filter,
                        rd: result.rdcost,
                    },
                );
            }
            if result.rdcost < budget {
                best_skip_rd = skip_rd;
                *best = Some(result);
            }
        }
        if !winner_only && interp_filter.is_some() {
            let budget = best.as_ref().map_or(best_rd_in, |w| w.rdcost);
            if let Some((result, skip_rd)) =
                evaluate_motion_modes(a, scratch, trial, interp_filter, budget, best_skip_rd)
            {
                best_skip_rd = skip_rd;
                *best = Some(result);
            }
        }
    };

    // av1_default_mode_order visits each mode across references before
    // advancing to the next mode. All candidates share the RD cutoff.
    let single_candidates = |mode| {
        candidates.iter().filter(move |a| {
            a.search_single
                && (mode == NEWMV || a.search_fixed_mv)
                && a.transform_search
                    .as_ref()
                    .is_none_or(|search| search.allows_single_mode(mode, a.ref_frame_id))
        })
    };
    let inherited = |mode, mv, motion| InterModeTrial {
        mode,
        mv,
        mv_rate: 0,
        motion,
    };
    for a in single_candidates(NEARESTMV) {
        try_mode(
            a,
            inherited(NEARESTMV, a.nearest_mv, None),
            None,
            scratch,
            &mut best,
        );
    }
    let syntax =
        |a: &InterLeafArgs<'_>, ms: &InterMotionSearch<'_>, ref_idx, delta| InterMotionSyntax {
            ref_idx,
            count: a.ref_mv_count,
            weight: ms.weight,
            delta,
            precision: ms.precision,
        };
    for a in single_candidates(NEWMV) {
        let Some(ms) = &a.motion_search else { continue };
        use crate::intrabc_search::{MV_SUBPEL_HIGH, MV_SUBPEL_NONE};
        let speed = a
            .transform_search
            .as_ref()
            .map_or(0, |search| search.cpu_used);
        let mut fullpel = [None; 3];
        let mut refined = [None; 3];
        let attempts =
            crate::rdopt_mv::get_drl_refmv_count(PredMode::NewMv, a.ref_mv_count as usize);
        // GOOD keeps low-weight DRL candidates for the closest reference in
        // each direction and on boosted frames. LAST2/LAST3 keep only their
        // strong candidates beyond index zero (ref_mv_idx_early_breakout).
        let prune_weak = matches!(a.ref_frame_id, 2 | 3)
            || !ms.nearest_reference
                && a.transform_search
                    .as_ref()
                    .is_some_and(|search| !search.boosted());
        for index in 0..attempts {
            if index > 0 && prune_weak && ms.weight[index] < REF_CAT_LEVEL {
                continue;
            }
            let ref_idx = index as i32;
            let ref_mv = if a.ref_mv_count == 0 {
                a.global_mv
            } else {
                ms.stack[index]
            };
            // handle_newmv limits the full-pel search at GOOD speeds 2 and 3
            // when the closest earlier DRL reference has a valid search result.
            let search_range = if speed >= 2 {
                let distance =
                    |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs().max((a.1 - b.1).abs());
                ms.stack[..index]
                    .iter()
                    .enumerate()
                    .map(|(prior, &base)| (prior, base, distance(base, ref_mv)))
                    .min_by_key(|&(_, _, difference)| difference)
                    .filter(|&(_, _, difference)| difference < (16 << 3))
                    .and_then(|(prior, base, difference)| {
                        single_newmv[prior][a.ref_frame_id as usize]
                            .map(|mv| (difference + distance(mv, base) + 4) >> 3)
                    })
            } else {
                None
            };
            let drl = syntax(a, ms, ref_idx, (0, 0)).drl_rate(NEWMV, a.costs);
            let Some((mv, rate, sse)) = ms.model.new_mv(
                a,
                ref_mv,
                search_range,
                ms.costs,
                ms.precision == MV_SUBPEL_HIGH,
                ms.precision == MV_SUBPEL_NONE,
                (speed >= 3 && attempts > 1).then_some(|mv, rate| {
                    let full_rate = rate + drl;
                    let duplicate = fullpel[..index]
                        .iter()
                        .flatten()
                        .any(|&(earlier, rate)| earlier == mv && rate <= full_rate);
                    fullpel[index] = Some((mv, full_rate));
                    !duplicate
                }),
            ) else {
                continue;
            };
            single_newmv[index][a.ref_frame_id as usize] = Some(mv);
            if speed > 0 && ms.precision != MV_SUBPEL_NONE && attempts > 1 {
                let full_rate = rate + drl;
                let duplicate =
                    refined[..index]
                        .iter()
                        .flatten()
                        .any(|&(earlier, rate, skipped)| {
                            earlier == mv && (skipped || rate <= full_rate)
                        });
                refined[index] = Some((mv, full_rate, duplicate));
                if duplicate {
                    continue;
                }
            }
            let best_sse = &mut newmv_sse[a.ref_frame_id as usize];
            *best_sse = (*best_sse).min(sse);
            try_mode(
                a,
                InterModeTrial {
                    mode: NEWMV,
                    mv,
                    mv_rate: rate,
                    motion: Some(syntax(a, ms, ref_idx, (mv.0 - ref_mv.0, mv.1 - ref_mv.1))),
                },
                None,
                scratch,
                &mut best,
            );
        }
    }
    for a in single_candidates(NEARMV) {
        let Some(ms) = &a.motion_search else {
            if a.ref_mv_count > 1 {
                try_mode(
                    a,
                    inherited(NEARMV, a.near_mv, None),
                    None,
                    scratch,
                    &mut best,
                );
            }
            continue;
        };
        let near_mv = |ref_idx: i32| {
            if a.ref_mv_count < 2 {
                // `get_this_mv` uses the global vector when the NEAR offset
                // lies outside the stack, even with GLOBALMV search disabled.
                a.global_mv
            } else {
                ms.stack[ref_idx as usize + 1]
            }
        };
        let attempts =
            crate::rdopt_mv::get_drl_refmv_count(PredMode::NearMv, a.ref_mv_count as usize);
        let mut search_indices = crate::rdopt_mv::IdxMask((1 << attempts) - 1);
        if attempts > 1
            && crate::tx_search::BLK_W_B[a.bsize] * crate::tx_search::BLK_H_B[a.bsize] > 64
        {
            let budget = best.as_ref().map_or(best_rd_in, |w| w.rdcost);
            let base_rate = ref_cost_single(
                a.costs,
                a.intra_inter_ctx,
                &a.single_ref_ctx,
                a.ref_frame_id,
            ) + a.single_comp_mode_rate
                + cost_mv_ref(a.costs, NEARMV, a.mode_context);
            let estimates = std::array::from_fn(|index| {
                if index >= attempts
                    || (index > 0
                        && matches!(a.ref_frame_id, 2 | 3)
                        && ms.weight[index + 1] < REF_CAT_LEVEL)
                {
                    return None;
                }
                let ref_idx = index as i32;
                let rate = base_rate + syntax(a, ms, ref_idx, (0, 0)).drl_rate(NEARMV, a.costs);
                Some(if rdcost(a.rdmult, rate, 0) > budget {
                    i64::MAX
                } else {
                    simple_translation_rd(
                        a,
                        &mut scratch.pred,
                        near_mv(ref_idx),
                        rate,
                        MotionPrediction::default(),
                    )
                })
            });
            search_indices = translation_indices(estimates, budget, 1.001);
        }
        for index in (0..attempts).filter(|&index| search_indices.get(index)) {
            let ref_idx = index as i32;
            let mv = near_mv(ref_idx);
            if a.ref_mv_count == 0
                && mv == a.nearest_mv
                && cost_mv_ref(a.costs, NEARMV, a.mode_context)
                    >= cost_mv_ref(a.costs, NEARESTMV, a.mode_context)
            {
                continue;
            }
            try_mode(
                a,
                inherited(NEARMV, mv, Some(syntax(a, ms, ref_idx, (0, 0)))),
                None,
                scratch,
                &mut best,
            );
        }
    }
    for a in single_candidates(GLOBALMV) {
        if a.enable_global_motion {
            try_mode(
                a,
                inherited(GLOBALMV, a.global_mv, None),
                Some(&newmv_sse),
                scratch,
                &mut best,
            );
        }
    }

    if let Some(a) = candidates.first().filter(|a| !a.compound_pairs.is_empty()) {
        crate::rdopt_skip::find_top_ref(&mut single_rd);
        let prune_level = a.transform_search.as_ref().map_or(0, |search| {
            match (search.cpu_used, search.boosted()) {
                (0, _) => 0,
                (1, true) | (3, false) => 2,
                (_, true) => 4,
                _ => 1,
            }
        });
        let states = (prune_level > 0).then(|| {
            let mut states = SingleStates::init();
            for (slot, mode) in [
                PredMode::NearestMv,
                PredMode::NearMv,
                PredMode::GlobalMv,
                PredMode::NewMv,
            ]
            .into_iter()
            .enumerate()
            {
                for a in candidates {
                    let reference = a.ref_frame_id;
                    if let Some((simple, modelled)) = single_stats[slot][reference as usize] {
                        states.collect_best(mode, i32::from(reference), simple, modelled);
                    }
                }
            }
            states.analyze(prune_level);
            states
        });
        compound::search(
            candidates,
            a.compound_pairs,
            &single_newmv,
            &single_modes,
            &single_rd,
            &single_model_rd,
            states.as_ref().map(|states| (states, prune_level)),
            scratch,
            &mut best,
            &mut best_skip_rd,
            best_rd_in,
        );
    }

    for candidate in motion_candidates.into_iter().flatten() {
        let budget = best.as_ref().map_or(best_rd_in, |w| w.rdcost);
        if let Some((result, skip_rd)) = evaluate_motion_modes(
            candidate.a,
            scratch,
            candidate.trial,
            Some(candidate.interp_filter),
            budget,
            best_skip_rd,
        ) {
            best_skip_rd = skip_rd;
            best = Some(result);
        }
    }

    if let Some(deferred) = scratch.deferred.take() {
        return deferred.search_transforms(candidates, scratch, best_rd_in, luma_gate);
    }
    *luma_gate = best.as_ref().map_or(i64::MAX, |w| w.luma_rdcost);
    best
}

fn fit_local_warp(
    a: &InterLeafArgs<'_>,
    mut samples: WarpSamples,
    (mv_row, mv_col): (i32, i32),
) -> Option<WarpedMotionParams> {
    use aom_dsp::inter::warp::{AFFINE, find_projection};
    if samples.np == 0 {
        return None;
    }
    let (w, h) = (
        crate::tx_search::BLK_W_B[a.bsize] as i32,
        crate::tx_search::BLK_H_B[a.bsize] as i32,
    );
    if samples.np > 1 {
        select_samples(&mut samples, mv_row, mv_col, w, h);
    }
    let mut params = WarpedMotionParams {
        wmtype: AFFINE,
        ..Default::default()
    };
    (find_projection(
        samples.np,
        &samples.pts,
        &samples.pts_inref,
        w,
        h,
        mv_row,
        mv_col,
        &mut params,
        a.mi_row,
        a.mi_col,
    ) == 0)
        .then_some(params)
}

fn refine_local_warp(
    a: &InterLeafArgs<'_>,
    motion: &InterMotionSearch<'_>,
    samples: WarpSamples,
    mut mv: (i32, i32),
    reference_mv: (i32, i32),
    mut warp: WarpedMotionParams,
    pred: &mut Vec<u16>,
) -> ((i32, i32), WarpedMotionParams) {
    use crate::intrabc_search::{MV_SUBPEL_HIGH, mv_err_cost};
    // WARP_SEARCH_SQUARE and its per-step masks (mcomp.c).
    const NEIGHBORS: [(i32, i32); 8] = [
        (0, -1),
        (1, 0),
        (0, 1),
        (-1, 0),
        (1, -1),
        (1, 1),
        (-1, -1),
        (-1, 1),
    ];
    const MASKS: [u8; 8] = [0x51, 0x32, 0xa4, 0xc8, 0x73, 0xb6, 0xd9, 0xec];
    let limits =
        crate::inter_me::subpel_mv_search_range(motion.model.block_mv_limits(a), reference_mv);
    let step = if motion.precision == MV_SUBPEL_HIGH {
        1
    } else {
        2
    };
    let (w, h) = (
        crate::tx_search::BLK_W_B[a.bsize],
        crate::tx_search::BLK_H_B[a.bsize],
    );
    let origin = (a.mi_col as usize * 4, a.mi_row as usize * 4);
    pred.resize(w * h, 0);
    let mut error = |mv: (i32, i32), warp: &WarpedMotionParams| {
        predict_inter_plane_with_warp(
            a.ref_frame,
            0,
            origin,
            (w, h),
            mv,
            (0, 0),
            0,
            a.bd,
            Some(warp),
            pred,
            w,
        );
        let variance =
            aom_dsp::dist::highbd_variance(pred, w, &a.src_y[a.off_y..], a.stride, w, h, a.bd).0;
        variance
            + mv_err_cost(
                mv.0 - reference_mv.0,
                mv.1 - reference_mv.1,
                motion.costs,
                crate::rd::av1_set_error_per_bit(a.rdmult),
            ) as u32
    };
    let mut best_error = error(mv, &warp);
    let mut mask = u8::MAX;
    for _ in 0..8 {
        let mut best = None;
        for (index, (row, col)) in NEIGHBORS.into_iter().enumerate() {
            if mask & (1 << index) == 0 {
                continue;
            }
            let next = (mv.0 + row * step, mv.1 + col * step);
            if !(limits.row_min..=limits.row_max).contains(&next.0)
                || !(limits.col_min..=limits.col_max).contains(&next.1)
            {
                continue;
            }
            if let Some(params) = fit_local_warp(a, samples, next) {
                let error = error(next, &params);
                if error < best_error {
                    best_error = error;
                    best = Some((next, params, MASKS[index]));
                }
            }
        }
        let Some(selected) = best else { break };
        (mv, warp, mask) = selected;
    }
    (mv, warp)
}

fn motion_mode_rate(a: &InterLeafArgs<'_>, decision: &BlockMotionMode) -> i32 {
    let Some(costs) = &a.costs.motion_mode else {
        return 0;
    };
    match decision.ceiling {
        0 => 0,
        1 => costs.obmc[a.bsize][decision.symbol() as usize],
        _ => costs.warp[a.bsize][decision.symbol() as usize],
    }
}

fn motion_residual_cost(
    a: &InterLeafArgs<'_>,
    decision: &BlockMotionMode,
    mode: i32,
    mode_rate: i32,
    residual: &InterResidual,
) -> (i32, i64, i64) {
    use crate::rdopt_single_state::{
        MotionBiasBlock, RdStatsBias, increase_motion_mode_rate, increase_motion_mode_rdstats,
    };
    let mut total = RdStatsBias {
        rate: mode_rate + residual.rate,
        dist: residual.dist,
        ..Default::default()
    };
    let mut y = RdStatsBias {
        rate: residual.luma_rate,
        dist: residual.luma_dist,
        ..Default::default()
    };
    if let Some(search) = a
        .motion_mode
        .as_ref()
        .filter(|_| decision.symbol() != SIMPLE_TRANSLATION || decision.use_global_warp)
    {
        let block = MotionBiasBlock {
            motion_mode: decision.symbol(),
            mode: crate::rdopt_mv::PredMode::from_i32(mode).expect("inter prediction mode"),
            bsize: a.bsize,
            has_second_ref: false,
            wmtype: [
                if decision.use_global_warp {
                    crate::compound_type::TransformationType::RotZoom
                } else {
                    crate::compound_type::TransformationType::Identity
                },
                crate::compound_type::TransformationType::Identity,
            ],
        };
        let skip = a.skip_costs[a.skip_ctx][usize::from(residual.skippable)];
        y.rate -= skip;
        increase_motion_mode_rdstats(&search.bias, &block, &mut total, Some(&mut y), None);
        y.rate += increase_motion_mode_rate(&search.bias, &block, skip);
    }
    (
        total.rate,
        total.dist,
        rdcost(a.rdmult, mode_rate + y.rate, y.dist),
    )
}

/// Re-evaluate the selected inter mode under WINNER_MODE_EVAL after intra
/// competition. Unboosted blocks may bypass the speed-3 pass when skipped.
pub(crate) fn refine_inter_winner(a: &InterLeafArgs<'_>, best: &mut InterBest) {
    let Some(ctx) = a.transform_search.as_ref() else {
        return;
    };
    if ctx.cpu_used != 3 || (best.skip_txfm && !ctx.boosted() && a.qindex > 70) {
        return;
    }

    use crate::tx_search::{BLK_H_B, BLK_W_B, MI_SIZE_HIGH_B, MI_SIZE_WIDE_B};
    let (bw, bh) = (BLK_W_B[a.bsize], BLK_H_B[a.bsize]);
    let (mi_w, mi_h) = (MI_SIZE_WIDE_B[a.bsize], MI_SIZE_HIGH_B[a.bsize]);
    let vis_w = 4 * mi_w.min((a.mi_cols - a.mi_col) as usize);
    let vis_h = 4 * mi_h.min((a.mi_rows - a.mi_row) as usize);
    let mv = (best.mv_row, best.mv_col);
    let filter = best.interp_filter;
    let prediction = MotionPrediction::from_candidate(a, best);
    let estimate = IRD_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let IrdScratch {
            pred,
            residual,
            tx_no_split_rd,
            ..
        } = &mut *scratch;
        pred.resize(bw * bh, 0);
        prediction.predict_luma(a, (bw, bh), mv, filter, pred);
        residual_full(
            a.src_y, a.off_y, a.stride, pred, bw, bh, vis_w, vis_h, residual,
        );
        let luma_sse = sse_visible(a.src_y, a.off_y, a.stride, pred, bw, vis_w, vis_h);
        let skips = crate::intrabc_search::predict_skip_txfm(
            residual,
            bw,
            bh,
            a.bsize,
            luma_sse,
            a.qindex,
            i32::from(a.bd),
            a.reduced_tx_set_used,
            1,
        );
        let chroma = ChromaBlock::from_leaf(a, mi_w, mi_h);
        search_inter_transform(
            a,
            ctx,
            pred,
            residual,
            chroma.as_ref(),
            mv,
            filter,
            prediction,
            skips.then_some(luma_sse),
            best.mode_rate,
            i64::MAX,
            true,
            None,
            tx_no_split_rd,
        )
    });
    if let Ok(residual) = estimate {
        let (rate, dist, _) =
            motion_residual_cost(a, &best.motion_mode, best.mode, best.mode_rate, &residual);
        let rd = rdcost(a.rdmult, rate, dist);
        if rd < best.rdcost {
            best.rate = rate;
            best.dist = dist;
            best.rdcost = rd;
            // The coding context combines the refined skip decision with
            // the initial mode's all-zero transform flag (rdopt.c).
            best.skip_txfm = best.skippable || residual.tx_type_map.is_empty();
            best.tx_type_map = residual.tx_type_map;
            best.inter_tx_size = residual.inter_tx_size;
        }
    }
}

struct PredictionStats {
    model: (i32, i64),
    luma_sse: i64,
    chroma_sse: i64,
    chroma_rd_sse: i64,
    skip_gate_dist: i64,
    luma_skip_dist: i64,
}

#[derive(Clone, Copy)]
enum FilterTrial {
    Search(Option<u8>),
    Selected(u8),
}

fn transform_gate_level(search: Option<&InterTransformSearch<'_>>) -> i32 {
    let Some(search) = search.filter(|search| !search.boosted()) else {
        return 0;
    };
    if search.update_type == crate::rd::FrameUpdateType::IntnlArf {
        return (search.cpu_used - 1).clamp(0, 1);
    }
    (search.cpu_used - 1).clamp(0, 2)
}

/// GOOD's full-plane `check_txfm_eval` at the leaf frame's speed.
fn inter_transform_gate(
    a: &InterLeafArgs<'_>,
    level: i32,
    best_skip_rd: i64,
    skip_rd: i64,
) -> bool {
    if level == 0 || best_skip_rd == i64::MAX {
        return true;
    }
    let variance =
        crate::partition_pick::perpixel_variance_y(a.src_y, a.off_y, a.stride, a.bsize, a.bd);
    crate::compound_type::check_txfm_eval(
        variance,
        a.qindex,
        a.bsize,
        best_skip_rd,
        skip_rd,
        level as usize,
        false,
    )
}

fn evaluate_inter_prediction(
    a: &InterLeafArgs<'_>,
    scratch: &mut IrdScratch,
    mv: (i32, i32),
    mode_rate: i32,
    best_rd: i64,
    best_skip_rd: i64,
    prediction: MotionPrediction<'_>,
    filter_trial: FilterTrial,
    tested_filter: &mut Option<u8>,
) -> Option<(u8, i32, InterResidual, i64)> {
    let bw = crate::tx_search::BLK_W_B[a.bsize];
    let bh = crate::tx_search::BLK_H_B[a.bsize];
    let mi_w = crate::tx_search::MI_SIZE_WIDE_B[a.bsize];
    let mi_h = crate::tx_search::MI_SIZE_HIGH_B[a.bsize];

    // Frame-visible extent of this block (edge blocks are partly outside).
    let vis_mi_w = mi_w.min((a.mi_cols - a.mi_col).max(0) as usize);
    let vis_mi_h = mi_h.min((a.mi_rows - a.mi_row).max(0) as usize);
    let vis_w = (vis_mi_w * 4).min(bw);
    let vis_h = (vis_mi_h * 4).min(bh);
    if vis_w == 0 || vis_h == 0 {
        return None;
    }

    let deferred = scratch.deferred.as_mut();
    let use_estimate = deferred.is_some();
    let pred_y = &mut scratch.pred;
    pred_y.resize(bw * bh, 0);
    let chroma = ChromaBlock::from_leaf(a, mi_w, mi_h);
    let cpred = &mut scratch.cpred;
    let cpu_used = a.transform_search.as_ref().map_or(0, |ctx| ctx.cpu_used);
    let crop = |uv, w: usize, h: usize| {
        a.transform_search
            .as_ref()
            .and_then(|ctx| ctx.env.pixels_to_frame_edge(a.mi_row, a.mi_col, uv))
            .map_or((w, h), |(crop_w, crop_h)| (w.min(crop_w), h.min(crop_h)))
    };
    let model_plane = |sse, bsize, w, h| {
        crate::interp_rd::model_rd_with_curvfit(
            bsize,
            sse,
            (w * h) as i32,
            a.dequant_ac,
            a.bd,
            a.rdmult,
        )
    };
    let mut predict = |filter| {
        prediction.predict_luma(a, (bw, bh), mv, filter, pred_y);
        let luma_sse = sse_visible(a.src_y, a.off_y, a.stride, pred_y, bw, vis_w, vis_h);
        let (model_w, model_h) = crop(false, vis_w, vis_h);
        let model_luma_sse = if (model_w, model_h) == (vis_w, vis_h) {
            luma_sse
        } else {
            sse_visible(a.src_y, a.off_y, a.stride, pred_y, bw, model_w, model_h)
        };
        let gate_luma_dist = scale_dist(model_luma_sse, a.bd);
        let model_sse = if cpu_used >= 1 {
            gate_luma_dist >> 4
        } else {
            luma_sse
        };
        let (mut model_rate, mut model_dist) = model_plane(model_sse, a.bsize, model_w, model_h);
        let mut chroma_sse = 0;
        let mut chroma_rd_sse = 0;
        let mut skip_gate_dist = gate_luma_dist;
        if let Some(c) = &chroma {
            for (plane, source) in [(1, a.src_u), (2, a.src_v)] {
                c.predict(a, plane, cpred, mv, filter, prediction);
                let (sse, rd_sse) = if a.weighted_chroma_distortion && a.bd > 8 {
                    highbd_chroma_error(a, source, cpred, c.width, c.vis_w, c.vis_h)
                } else {
                    let sse =
                        sse_visible(source, a.off_uv, a.stride, cpred, c.width, c.vis_w, c.vis_h);
                    (sse, sse << 4)
                };
                chroma_sse += sse;
                chroma_rd_sse += rd_sse;
                if cpu_used >= 2 || use_estimate {
                    let (w, h) = crop(true, c.vis_w, c.vis_h);
                    let visible_sse = if (w, h) == (c.vis_w, c.vis_h) {
                        sse
                    } else {
                        sse_visible(source, a.off_uv, a.stride, cpred, c.width, w, h)
                    };
                    skip_gate_dist += scale_dist(visible_sse, a.bd);
                } else if cpu_used == 0 {
                    let (rate, dist) = model_plane(sse, c.plane_bsize, c.vis_w, c.vis_h);
                    model_rate = model_rate.saturating_add(rate);
                    model_dist += dist;
                }
            }
        }
        PredictionStats {
            model: (model_rate, model_dist),
            luma_sse,
            chroma_sse,
            chroma_rd_sse,
            skip_gate_dist,
            luma_skip_dist: gate_luma_dist,
        }
    };
    let ss = if a.monochrome {
        (0, 0)
    } else {
        (a.ss_x, a.ss_y)
    };
    let integer = |mv: (i32, i32)| mv.0 % (8 << ss.1) == 0 && mv.1 % (8 << ss.0) == 0;
    let integer_prediction = integer(mv)
        && prediction
            .compound
            .is_none_or(|compound| integer(compound.vectors[1]));
    let interp_ctx = prediction.interp_ctx.unwrap_or(a.interp_ctx);
    let (interp_filter, rs, stats) = if let FilterTrial::Selected(filter) = filter_trial {
        (usize::from(filter), 0, predict(filter))
    } else if prediction.skip_interp_filter {
        (0, 0, predict(0))
    } else if let FilterTrial::Search(Some(filter)) = filter_trial {
        let rate = a.interp_costs.0[interp_ctx][filter as usize];
        (usize::from(filter), rate, predict(filter))
    } else if cpu_used >= 2 {
        // GOOD enables adaptive search at speed 2. The one-pass encoder
        // leaves interp_filter_search_mask zero, so only regular is tried.
        let rate = a.interp_costs.0[interp_ctx][crate::interp_rd::EIGHTTAP_REGULAR];
        (crate::interp_rd::EIGHTTAP_REGULAR, rate, predict(0))
    } else {
        let mut predicted = None;
        let (filter, rate) = crate::interp_rd::pick_interp_filter(
            a.interp_costs,
            interp_ctx,
            a.use_more_sharp_interp,
            a.rdmult,
            |filter| {
                if !integer_prediction || predicted.is_none() {
                    predicted = Some((filter, predict(filter as u8)));
                }
                predicted.as_ref().unwrap().1.model
            },
        );
        let (previous, mut stats) = predicted.expect("the regular prediction is evaluated first");
        if !integer_prediction && previous != filter {
            stats = predict(filter as u8);
        }
        (filter, rate, stats)
    };
    let PredictionStats {
        luma_sse,
        chroma_sse,
        chroma_rd_sse,
        model: (model_rate, model_dist),
        skip_gate_dist,
        luma_skip_dist,
    } = stats;
    let modelled_rd = rdcost(a.rdmult, rs.saturating_add(model_rate), model_dist);
    scratch.modelled_rd = modelled_rd;
    if matches!(filter_trial, FilterTrial::Search(_))
        && prediction.warp.is_none()
        && prediction.obmc.is_none()
        && cpu_used >= 1
        && best_rd != i64::MAX
        && (modelled_rd >> 3) * 3 > best_rd
    {
        return None;
    }
    if best_rd != i64::MAX
        && prediction
            .single_model_rd
            .is_some_and(|single_rd| (modelled_rd >> 3) * 6 > single_rd)
    {
        return None;
    }
    // OBMC reuses the translational filter even if that prediction could not
    // beat the current transform budget.
    *tested_filter = Some(interp_filter as u8);
    // libaom records the interpolation estimate before motion-mode search
    // rejects a NEWMV with zero delta. Compound pruning still uses that cost.
    if prediction.model_only {
        return None;
    }
    scratch.luma_skip_rd = rdcost(a.rdmult, mode_rate + rs, luma_skip_dist);
    if let Some(search) = deferred {
        let (rate, dist) = search.model.est_rate_dist(skip_gate_dist)?;
        let rd = rdcost(a.rdmult, mode_rate + rs + rate, dist);
        if rd as f64 * 0.80 > search.best_estimate as f64 {
            return None;
        }
        search.best_estimate = search.best_estimate.min(rd);
        let stats = InterResidual {
            rate,
            dist,
            sse: skip_gate_dist,
            estimate: Some(InterModeEstimate {
                sse: skip_gate_dist,
                rd,
            }),
            luma_rate: 0,
            luma_dist: scale_dist(luma_sse, a.bd),
            skippable: false,
            tx_type_map: Vec::new(),
            inter_tx_size: [0; 16],
        };
        return Some((interp_filter as u8, rs, stats, i64::MAX));
    }
    let skip_rd = rdcost(a.rdmult, mode_rate + rs, skip_gate_dist);
    let gate_level = transform_gate_level(a.transform_search.as_ref());
    if !inter_transform_gate(a, gate_level, best_skip_rd, skip_rd) {
        return None;
    }

    // --- SKIP gate: C's own `predict_skip_txfm` fast path ---
    residual_full(
        a.src_y,
        a.off_y,
        a.stride,
        pred_y,
        bw,
        bh,
        vis_w,
        vis_h,
        &mut scratch.residual,
    );
    let residual = &scratch.residual[..];
    let skips = crate::intrabc_search::predict_skip_txfm(
        residual,
        bw,
        bh,
        a.bsize,
        luma_sse,
        a.qindex,
        i32::from(a.bd),
        a.reduced_tx_set_used,
        a.skip_txfm_level,
    );
    let residual = if !skips || chroma_sse > 0 && a.transform_search.is_some() {
        match search_inter_transform(
            a,
            a.transform_search.as_ref()?,
            pred_y,
            residual,
            chroma.as_ref(),
            mv,
            interp_filter as u8,
            prediction,
            skips.then_some(luma_sse),
            mode_rate + rs,
            best_rd,
            false,
            Some(&mut scratch.luma_record),
            &mut scratch.tx_no_split_rd,
        ) {
            Ok(residual) => residual,
            Err(TransformRejection::InvalidLuma) => {
                *tested_filter = None;
                return None;
            }
            Err(TransformRejection::OutsideBudget) => return None,
        }
    } else {
        let dist = if a.weighted_chroma_distortion {
            // av1_merge_rd_stats_weighted combines the summed U/V RD stats.
            scale_dist(luma_sse, a.bd) + chroma_rd_sse * 15 / 16
        } else {
            scale_dist(luma_sse + chroma_sse, a.bd)
        };
        InterResidual {
            rate: a.skip_costs[a.skip_ctx][1],
            dist,
            sse: dist,
            estimate: None,
            luma_rate: a.skip_costs[a.skip_ctx][1],
            luma_dist: scale_dist(luma_sse, a.bd),
            skippable: true,
            tx_type_map: Vec::new(),
            inter_tx_size: [crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[a.bsize]; 16],
        }
    };
    // av1_txfm_search discards an all-zero transform result whose coded
    // skip RD exceeds the budget before it can rank the single reference.
    if residual.skippable
        && rdcost(a.rdmult, mode_rate + rs + residual.rate, residual.dist) > best_rd
    {
        return None;
    }
    if residual.sse != residual.dist
        && let Some(models) = a
            .transform_search
            .as_ref()
            .and_then(|search| search.inter_rd_models)
    {
        models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[a.bsize]
            .push(a.bsize, residual.sse, residual.dist, residual.rate);
    }
    Some((interp_filter as u8, rs, residual, skip_rd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inter_costs::{LAST_FRAME, ref_cost_single_last};

    fn flat_ref(w: usize, h: usize, val: u16) -> RefFrame {
        RefFrame {
            y: vec![val; w * h],
            u: vec![val; (w / 2) * (h / 2)],
            v: vec![val; (w / 2) * (h / 2)],
            stride: w,
            stride_uv: w / 2,
            width: w,
            height: h,
            width_uv: w / 2,
            height_uv: h / 2,
            order_hint: 0,
        }
    }

    #[test]
    fn skip_rd_uses_nearestmv_rate_and_resolved_chroma_weight() {
        let costs = crate::inter_costs::derive_inter_mode_costs(
            &crate::inter_costs::InterFrameCdfs::defaults(),
        );
        let skip_costs = [[100i32, 50]; 3];
        let rf = flat_ref(64, 64, 128);
        let src = vec![128u16; 64 * 64];
        let src_uv = vec![128u16; 32 * 32];
        let a = InterLeafArgs {
            bsize: 12, // BLOCK_64X64
            mi_row: 0,
            mi_col: 0,
            mi_rows: 16,
            mi_cols: 16,
            monochrome: true,
            is_chroma_ref: false,
            ss_x: 1,
            ss_y: 1,
            bd: 8,
            stride: 64,
            src_y: &src,
            src_u: &src_uv,
            src_v: &src_uv,
            off_y: 0,
            off_uv: 0,
            ref_frame: &rf,
            ref_frame_id: LAST_FRAME as i8,
            motion_mode: None,
            search_single: true,
            search_fixed_mv: true,
            tpl_prune: None,
            compound_pairs: &[],
            mode_context: 0,
            nearest_mv: (0, 0),
            near_mv: (0, 0),
            global_mv: (0, 0),
            global_warp: None,
            global_wmtype: 0,
            enable_global_motion: true,
            ref_mv_count: 1,
            motion_search: None,
            rdmult: 100,
            qindex: 240,
            reduced_tx_set_used: false,
            costs: &costs,
            skip_costs: &skip_costs,
            skip_ctx: 0,
            skip_txfm_level: 1,
            intra_inter_ctx: 0,
            single_ref_ctx: SingleRefCtx::default(),
            single_comp_mode_rate: 0,
            interp_costs: &crate::interp_rd::SwitchableInterpCosts::from_default_cdfs(),
            interp_ctx: 3,
            use_more_sharp_interp: false,
            weighted_chroma_distortion: false,
            dequant_ac: 0,
            transform_search: None,
        };
        // With a perfect match, the default CDFs favor NEARESTMV over GLOBALMV.
        let best = rd_pick_inter_mode_sb(&a, i64::MAX).expect("a perfect match must be codeable");
        assert_eq!(
            best.mode, NEARESTMV,
            "NEARESTMV is the cheapest zero-MV mode"
        );
        assert_eq!(best.dist, 0, "identical source and reference ⇒ zero SSE");
        assert!(best.skip_txfm);
        assert_eq!(best.ref_frame0, LAST_FRAME as i8);
        // Anti-vacuity: the rate must contain all four components — ref +
        // mode + the switchable interp-filter rs (REGULAR at ctx 3 here:
        // zero model stats and no sharp bias keep the baseline filter) +
        // skip.
        let interp = crate::interp_rd::SwitchableInterpCosts::from_default_cdfs();
        let expect_rate = ref_cost_single_last(&costs, 0, &SingleRefCtx::default())
            + cost_mv_ref(&costs, NEARESTMV, 0)
            + crate::interp_rd::SWITCHABLE_INTERP_RATE_FACTOR * interp.0[3][0]
            + skip_costs[0][1];
        assert_eq!(best.rate, expect_rate);

        // Four 32x32 chroma transforms in a 128x128 4:2:0 block.
        let rf = flat_ref(128, 128, 128);
        let src_y = vec![128; 128 * 128];
        let mut src_u = vec![128; 128 * 64];
        for (offset, residual) in [(0, 2), (32, 3), (32 * 128, 1), (32 * 128 + 32, 3)] {
            src_u[offset] += residual;
        }
        let mut weighted = InterLeafArgs {
            bsize: 15, // BLOCK_128X128
            mi_rows: 32,
            mi_cols: 32,
            monochrome: false,
            is_chroma_ref: true,
            stride: 128,
            src_y: &src_y,
            src_u: &src_u,
            src_v: &src_y,
            ref_frame: &rf,
            ref_frame_id: LAST_FRAME as i8,
            motion_mode: None,
            search_single: true,
            search_fixed_mv: true,
            tpl_prune: None,
            compound_pairs: &[],
            weighted_chroma_distortion: true,
            ..a
        };
        let dist = |a: &InterLeafArgs<'_>| rd_pick_inter_mode_sb(a, i64::MAX).unwrap().dist;
        assert_eq!(dist(&weighted), 23 * 15);
        weighted.bd = 10;
        // Round the four SSEs [4, 9, 1, 9] individually to [0, 1, 0, 1]
        // before the x16 RD scale and 15/16 weight.
        assert_eq!(dist(&weighted), 2 * 15);
    }

    /// A luma predictor miss requires a transform context to evaluate the residual.
    #[test]
    fn high_residual_block_declines_without_transform_context() {
        let costs = crate::inter_costs::derive_inter_mode_costs(
            &crate::inter_costs::InterFrameCdfs::defaults(),
        );
        let skip_costs = [[100i32, 50]; 3];
        let rf = flat_ref(64, 64, 0);
        // A high-contrast source against a flat-zero reference.
        let mut src = vec![0u16; 64 * 64];
        for (i, p) in src.iter_mut().enumerate() {
            *p = if (i / 64 + i % 64) % 2 == 0 { 0 } else { 255 };
        }
        let src_uv = vec![128u16; 32 * 32];
        let a = InterLeafArgs {
            bsize: 12,
            mi_row: 0,
            mi_col: 0,
            mi_rows: 16,
            mi_cols: 16,
            monochrome: true,
            is_chroma_ref: false,
            ss_x: 1,
            ss_y: 1,
            bd: 8,
            stride: 64,
            src_y: &src,
            src_u: &src_uv,
            src_v: &src_uv,
            off_y: 0,
            off_uv: 0,
            ref_frame: &rf,
            ref_frame_id: LAST_FRAME as i8,
            motion_mode: None,
            search_single: true,
            search_fixed_mv: true,
            tpl_prune: None,
            compound_pairs: &[],
            mode_context: 0,
            nearest_mv: (0, 0),
            near_mv: (0, 0),
            global_mv: (0, 0),
            global_warp: None,
            global_wmtype: 0,
            enable_global_motion: true,
            ref_mv_count: 1,
            motion_search: None,
            rdmult: 100,
            // A LOW qindex: fine quantization ⇒ the residual will not be
            // predicted away.
            qindex: 20,
            reduced_tx_set_used: false,
            costs: &costs,
            skip_costs: &skip_costs,
            skip_ctx: 0,
            skip_txfm_level: 1,
            intra_inter_ctx: 0,
            single_ref_ctx: SingleRefCtx::default(),
            single_comp_mode_rate: 0,
            interp_costs: &crate::interp_rd::SwitchableInterpCosts::from_default_cdfs(),
            interp_ctx: 3,
            use_more_sharp_interp: false,
            weighted_chroma_distortion: false,
            dequant_ac: 0,
            transform_search: None,
        };
        assert!(
            rd_pick_inter_mode_sb(&a, i64::MAX).is_none(),
            "the high-residual block requires a transform context"
        );
    }

    /// A tight `best_rd_in` budget must reject the candidate — the arm never
    /// returns a winner worse than the caller's incumbent (C's `ref_best_rd`).
    #[test]
    fn respects_ref_best_rd_budget() {
        let costs = crate::inter_costs::derive_inter_mode_costs(
            &crate::inter_costs::InterFrameCdfs::defaults(),
        );
        let skip_costs = [[100i32, 50]; 3];
        let rf = flat_ref(64, 64, 128);
        let src = vec![128u16; 64 * 64];
        let src_uv = vec![128u16; 32 * 32];
        let mk = |budget: i64| {
            let a = InterLeafArgs {
                bsize: 12,
                mi_row: 0,
                mi_col: 0,
                mi_rows: 16,
                mi_cols: 16,
                monochrome: true,
                is_chroma_ref: false,
                ss_x: 1,
                ss_y: 1,
                bd: 8,
                stride: 64,
                src_y: &src,
                src_u: &src_uv,
                src_v: &src_uv,
                off_y: 0,
                off_uv: 0,
                ref_frame: &rf,
                ref_frame_id: LAST_FRAME as i8,
                motion_mode: None,
                search_single: true,
                search_fixed_mv: true,
                tpl_prune: None,
                compound_pairs: &[],
                mode_context: 0,
                nearest_mv: (0, 0),
                near_mv: (0, 0),
                global_mv: (0, 0),
                global_warp: None,
                global_wmtype: 0,
                enable_global_motion: true,
                ref_mv_count: 1,
                motion_search: None,
                rdmult: 100,
                qindex: 240,
                reduced_tx_set_used: false,
                costs: &costs,
                skip_costs: &skip_costs,
                skip_ctx: 0,
                skip_txfm_level: 1,
                intra_inter_ctx: 0,
                single_ref_ctx: SingleRefCtx::default(),
                single_comp_mode_rate: 0,
                interp_costs: &crate::interp_rd::SwitchableInterpCosts::from_default_cdfs(),
                interp_ctx: 3,
                use_more_sharp_interp: false,
                weighted_chroma_distortion: false,
                dequant_ac: 0,
                transform_search: None,
            };
            rd_pick_inter_mode_sb(&a, budget)
        };
        assert!(mk(i64::MAX).is_some(), "unbounded budget accepts");
        assert!(mk(0).is_none(), "a zero budget must reject every candidate");
    }
}
