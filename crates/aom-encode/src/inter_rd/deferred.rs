//! Transform search for modes shortlisted by the tile's fitted RD model.

use crate::rdopt_model::InterModeRdModel;

use super::{
    FilterTrial, InterBest, InterLeafArgs, IrdScratch, MotionPrediction, NEARESTMV,
    evaluate_inter_prediction, inter_transform_gate, motion_residual_cost, rdcost,
    transform_gate_level,
};

#[derive(Clone, Copy)]
pub(super) struct InterModeEstimate {
    pub(super) sse: i64,
    pub(super) rd: i64,
}

pub(super) struct DeferredInterSearch {
    pub(super) model: InterModeRdModel,
    pub(super) best_estimate: i64,
    pub(super) candidates: Vec<(InterBest, InterModeEstimate)>,
}

impl DeferredInterSearch {
    pub(super) fn search_transforms(
        mut self,
        args: &[InterLeafArgs<'_>],
        scratch: &mut IrdScratch,
        mut budget: i64,
        luma_gate: &mut i64,
    ) -> Option<InterBest> {
        use crate::rd::FrameUpdateType::Lf;
        use crate::rdopt_mv::PredMode;

        // Stable sorting preserves the original mode order when estimates tie.
        self.candidates.sort_by_key(|(_, estimate)| estimate.rd);
        let (_, top) = self.candidates.first()?;
        let top_rd = top.rd;
        let search = args[0].transform_search.as_ref()?;
        let hd = search.env.frame_min_dim() >= 720;
        let max_candidates = match (search.cpu_used, search.update_type, hd) {
            (3, Lf, _) => 6,
            (2, Lf, true) => 10,
            (2, Lf, false) => 9,
            _ => usize::MAX,
        };
        let per_mode_threshold = match (search.cpu_used, search.boosted(), hd) {
            (3, false, true) => 4,
            (3, false, false) => 3,
            _ => usize::MAX,
        };
        let mut mode_counts = [0; PredMode::NewNewMv as usize + 1];
        let mut candidate_limit = self.candidates.len();
        let mut evaluated = 0;
        let mut newmv_evaluated = false;
        let mut best_skip_rd = i64::MAX;
        let mut best_partition_rd = i64::MAX;
        let mut best = None;
        for (index, (mut candidate, estimate)) in self.candidates.into_iter().enumerate() {
            if index >= candidate_limit || estimate.rd as f64 * 0.80 > top_rd as f64 {
                break;
            }
            let mode = candidate.mode as usize;
            if evaluated > per_mode_threshold
                && mode_counts[mode] > usize::from(candidate.mode == NEARESTMV)
            {
                continue;
            }
            let a = args
                .iter()
                .find(|a| a.ref_frame_id == candidate.ref_frame0)?;
            let skip_rd = rdcost(a.rdmult, candidate.mode_rate, estimate.sse);
            if !inter_transform_gate(a, transform_gate_level(Some(search)), best_skip_rd, skip_rd) {
                continue;
            }
            evaluated += 1;
            newmv_evaluated |= PredMode::from_i32(candidate.mode).is_some_and(PredMode::have_newmv);
            mode_counts[mode] += 1;
            let Some((_, _, residual, _)) = evaluate_inter_prediction(
                a,
                scratch,
                (candidate.mv_row, candidate.mv_col),
                candidate.mode_rate,
                budget,
                i64::MAX,
                MotionPrediction::from_candidate(a, &candidate),
                FilterTrial::Selected(candidate.interp_filter),
                &mut None,
            ) else {
                continue;
            };
            let (rate, dist, luma_rdcost) = motion_residual_cost(
                a,
                &candidate.motion_mode,
                candidate.mode,
                candidate.mode_rate,
                &residual,
            );
            let rd = rdcost(a.rdmult, rate, dist);
            // The best transform result sets the intra luma gate even if
            // its full RD cost exceeds the remaining partition budget.
            if rd < best_partition_rd {
                best_partition_rd = rd;
                *luma_gate = luma_rdcost;
            }
            if rd < budget {
                candidate.rate = rate;
                candidate.dist = dist;
                candidate.rdcost = rd;
                candidate.luma_rdcost = luma_rdcost;
                candidate.skip_txfm = residual.tx_type_map.is_empty();
                candidate.skippable = residual.skippable;
                candidate.tx_type_map = residual.tx_type_map;
                candidate.inter_tx_size = residual.inter_tx_size;
                if index == 0 && search.cpu_used >= 2 && !search.boosted() {
                    let qindex = a.qindex as usize;
                    if candidate.skip_txfm {
                        candidate_limit = candidate_limit.min([2, 3, 5, 7, 9][(5 * qindex) >> 8]);
                    } else if candidate.motion_mode.compound.is_some() {
                        let cap = if search.cpu_used == 2 { 4 } else { 3 };
                        candidate_limit = candidate_limit.min([10, 7, 5, cap][(4 * qindex) >> 8]);
                    }
                }
                best = Some(candidate);
                best_skip_rd = skip_rd;
                budget = rd;
            }
            if evaluated > max_candidates && newmv_evaluated {
                break;
            }
        }
        best
    }
}
