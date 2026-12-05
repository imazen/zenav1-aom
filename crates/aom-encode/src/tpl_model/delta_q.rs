use aom_dsp::quant::av1_dc_quant_qtx;

use crate::allintra_vis::{av1_adjust_q_from_delta_q_res, av1_get_deltaq_offset};
use crate::rd::LookaheadInterRdmult;

use super::{RDDIV_BITS, TPL_DEP_COST_SCALE_LOG2, TplDepFrame, TplDepStats, TplParams};
use super::{rdcost_i64_rate, tpl_ptr_pos};

pub(crate) const OBJECTIVE_DELTA_Q_RES: i32 = 4;

/// Superblock quantizer targets and coding-block RD weights derived from TPL.
#[derive(Clone, Copy)]
pub struct TplDeltaQFrame<'a> {
    frame: &'a TplDepFrame,
    shift: u8,
    sb_mi: i32,
    bit_depth: u8,
    base_qindex: i32,
    r0: f64,
    pub(crate) inter_rdmult: Option<LookaheadInterRdmult>,
}

#[derive(Default)]
struct BlockCosts {
    intra: f64,
    dependent: f64,
    regularized: f64,
    weight: f64,
    rate: f64,
    dist: f64,
    sse: f64,
}

impl TplParams {
    /// Build the objective delta-q model if its estimated RD savings pay for
    /// signaling the superblock deltas.
    pub fn objective_delta_q(
        &self,
        index: i32,
        bit_depth: u8,
        base_qindex: i32,
        sb_mi: i32,
    ) -> Option<TplDeltaQFrame<'_>> {
        if base_qindex == 0 || !self.tpl_stats_ready(index) {
            return None;
        }
        let frame = &self.frames[index as usize];
        let mut model = TplDeltaQFrame {
            frame,
            shift: self.tpl_stats_block_mis_log2,
            sb_mi,
            bit_depth,
            base_qindex,
            r0: 1.0,
            inter_rdmult: None,
        };
        // process_tpl_stats_frame (encoder_utils.c).
        let mut totals = BlockCosts::default();
        for cell in model.cells(0, 0, frame.mi_rows, frame.mi_cols) {
            let (dist, dependency, weight) = model.cell_costs(cell);
            totals.intra += dist.ln() * weight;
            totals.dependent += (dist + dependency).ln() * weight;
            totals.weight += weight;
        }
        model.r0 = ((totals.intra - totals.dependent) / (1.0 + totals.weight)).exp();

        // allow_deltaq_mode (encodeframe.c).
        let mut delta_rdcost = 0;
        let frame_step = f64::from(av1_dc_quant_qtx(base_qindex, 0, bit_depth));
        let signal_cost = rdcost_i64_rate(frame.base_rdmult, 4 * 256, 0);
        for row in (0..frame.mi_rows).step_by(sb_mi as usize) {
            for col in (0..frame.mi_cols).step_by(sb_mi as usize) {
                let (target, rk, rb, costs) = model.superblock(row, col);
                let sb_step = f64::from(av1_dc_quant_qtx(target, 0, bit_depth));
                let dist = (costs.dist * (sb_step / frame_step).powf(2.0)).min(costs.sse);
                let rate = costs.rate * (frame_step / sb_step);
                let delta = ((dist - costs.dist) / rk) as i64
                    + signal_cost
                    + rdcost_i64_rate(frame.base_rdmult, (rate - costs.rate) as i64, 0);
                if aom_dsp::trace_on!(aom_dsp::trace::Trace::Dq) {
                    let r0 = model.r0;
                    aom_dsp::trace_out!(
                        "[dq-objective] sb=({row},{col}) q={base_qindex} raw={target} r0={r0:.15} rk={rk:.15} rb={rb:.15} drd={delta}"
                    );
                }
                delta_rdcost += delta;
            }
        }
        (delta_rdcost < 0).then_some(model)
    }
}

impl TplDeltaQFrame<'_> {
    fn cells(
        &self,
        row: i32,
        col: i32,
        rows: i32,
        cols: i32,
    ) -> impl Iterator<Item = &TplDepStats> {
        let step = 1 << self.shift;
        let col_end = (col + cols).min(self.frame.mi_cols);
        (row..(row + rows).min(self.frame.mi_rows))
            .step_by(step)
            .flat_map(move |r| {
                (col..col_end).step_by(step).map(move |c| {
                    &self.frame.stats[tpl_ptr_pos(r, c, self.frame.stride, self.shift) as usize]
                })
            })
    }

    fn cell_costs(&self, cell: &TplDepStats) -> (f64, f64, f64) {
        (
            (cell.recrf_dist << RDDIV_BITS) as f64,
            rdcost_i64_rate(self.frame.base_rdmult, cell.mc_dep_rate, cell.mc_dep_dist) as f64,
            cell.srcrf_dist as f64,
        )
    }

    // av1_get_q_for_deltaq_objective (encodeframe_utils.c).
    fn superblock(&self, row: i32, col: i32) -> (i32, f64, f64, BlockCosts) {
        let mut costs = BlockCosts::default();
        for cell in self.cells(row, col, self.sb_mi, self.sb_mi) {
            let (dist, dependency, weight) = self.cell_costs(cell);
            costs.intra += dist.ln() * weight;
            costs.dependent += (dist + dependency).ln() * weight;
            costs.regularized += (3.0 * dist + dependency).ln() * weight;
            costs.weight += weight;
            costs.dist += (cell.srcrf_dist << RDDIV_BITS) as f64;
            costs.sse += (cell.srcrf_sse << RDDIV_BITS) as f64;
            costs.rate += (cell.srcrf_rate << TPL_DEP_COST_SCALE_LOG2) as f64;
        }
        let weight = 1.0 + costs.weight;
        let rk = ((costs.intra - costs.dependent) / weight).exp();
        let rb = ((costs.intra - costs.regularized) / weight).exp();
        let range = OBJECTIVE_DELTA_Q_RES * 9 - 1;
        let offset = av1_get_deltaq_offset(self.bit_depth, self.base_qindex, self.r0 / rk)
            .clamp(-range, range);
        let target = (self.base_qindex + offset).clamp(0, 255);
        (target, rk, rb, costs)
    }

    /// Quantize the SB target relative to the tile's previous quantizer.
    pub fn sb_qindex(&self, row: i32, col: i32, previous: i32) -> i32 {
        let (target, _, _, _) = self.superblock(row, col);
        av1_adjust_q_from_delta_q_res(OBJECTIVE_DELTA_Q_RES, previous, target)
    }

    /// Regularized SB dependency ratio for coding-block RD decisions.
    pub fn sb_rd_weight(&self, row: i32, col: i32) -> f64 {
        let (_, _, rb, _) = self.superblock(row, col);
        rb
    }

    /// Adjust the SB multiplier for a coding block (`av1_get_cb_rdmult`).
    pub fn block_rdmult(
        &self,
        row: i32,
        col: i32,
        rows: i32,
        cols: i32,
        sb_weight: f64,
        sb_rdmult: i32,
    ) -> i32 {
        let mut costs = BlockCosts::default();
        for cell in self.cells(row, col, rows, cols) {
            let (dist, dependency, weight) = self.cell_costs(cell);
            costs.intra += dist.ln() * weight;
            costs.regularized += (3.0 * dist + dependency).ln() * weight;
            costs.weight += weight;
        }
        if costs.weight == 0.0 || sb_weight == 0.0 {
            return sb_rdmult;
        }
        let block_weight = ((costs.intra - costs.regularized) / costs.weight).exp();
        ((f64::from(sb_rdmult) * (block_weight / sb_weight)) as i32).max(1)
    }
}
