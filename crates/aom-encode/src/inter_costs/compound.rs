//! Compound reference and prediction-mode probabilities for GOOD inter frames.

use aom_dsp::entropy::default_cdfs::{
    DEFAULT_COMP_BWDREF, DEFAULT_COMP_REF, DEFAULT_COMP_REF_TYPE, DEFAULT_COMPOUND_IDX,
    DEFAULT_INTER_COMPOUND_MODE, DEFAULT_UNI_COMP_REF,
};
use aom_dsp::entropy::{enc::OdEcEnc, partition as ep};
use aom_dsp::txb::cost_tokens_from_cdf;

use crate::intrabc_search::DvCell;

/// Regular compound groups use index one. An adjacent ALTREF-only block also
/// contributes one when pricing the index for an average predictor.
pub(crate) fn average_context(
    offsets: [i32; 2],
    above: Option<&DvCell>,
    left: Option<&DvCell>,
) -> usize {
    let neighbor = |cell: &DvCell| cell.ref_frame1 > 0 || cell.ref_frame0 == 7;
    usize::from(above.is_some_and(neighbor))
        + usize::from(left.is_some_and(neighbor))
        + 3 * usize::from(offsets[0].abs() == offsets[1].abs())
}

#[derive(Clone, Copy)]
pub(crate) struct CompoundRefContexts([usize; 9]);

impl CompoundRefContexts {
    pub(crate) fn new(ref_counts: &[u8; 8], above: Option<&DvCell>, left: Option<&DvCell>) -> Self {
        let refs = |cell: Option<&DvCell>| {
            cell.map_or((0, -1, false), |cell| {
                (
                    i32::from(cell.ref_frame0),
                    i32::from(cell.ref_frame1),
                    cell.use_intrabc,
                )
            })
        };
        let (a0, a1, ai) = refs(above);
        let (l0, l1, li) = refs(left);
        Self(
            [
                ep::get_comp_reference_type_context(
                    above.is_some(),
                    a0,
                    a1,
                    ai,
                    left.is_some(),
                    l0,
                    l1,
                    li,
                ),
                ep::single_ref_p1_context(ref_counts),
                ep::pred_ctx_last2_or_l3gld(ref_counts),
                ep::pred_ctx_last3_or_gld(ref_counts),
                ep::pred_ctx_ll2_or_l3gld(ref_counts),
                ep::pred_ctx_last_or_last2(ref_counts),
                ep::pred_ctx_last3_or_gld(ref_counts),
                ep::pred_ctx_brfarf2_or_arf(ref_counts),
                ep::pred_ctx_brf_or_arf2(ref_counts),
            ]
            .map(|ctx| ctx as usize),
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompoundModeCdfs {
    // Indexed by the reference context, then the nine compound slots of
    // write_ref_frames (its blob indices 1 through 9).
    reference: [[[u16; 3]; 9]; 5],
    pub(crate) mode: [[u16; 9]; 8],
    pub(crate) average: [[u16; 3]; 6],
}

impl Default for CompoundModeCdfs {
    fn default() -> Self {
        Self {
            reference: std::array::from_fn(|ref_type_ctx| {
                let ctx = ref_type_ctx.min(2);
                [
                    DEFAULT_COMP_REF_TYPE[ref_type_ctx],
                    DEFAULT_UNI_COMP_REF[ctx][0],
                    DEFAULT_UNI_COMP_REF[ctx][1],
                    DEFAULT_UNI_COMP_REF[ctx][2],
                    DEFAULT_COMP_REF[ctx][0],
                    DEFAULT_COMP_REF[ctx][1],
                    DEFAULT_COMP_REF[ctx][2],
                    DEFAULT_COMP_BWDREF[ctx][0],
                    DEFAULT_COMP_BWDREF[ctx][1],
                ]
            }),
            mode: DEFAULT_INTER_COMPOUND_MODE,
            average: DEFAULT_COMPOUND_IDX,
        }
    }
}

impl CompoundModeCdfs {
    pub(crate) fn reset_cdf_counters(&mut self) {
        for row in self.reference.iter_mut().flatten() {
            row[2] = 0;
        }
        for row in &mut self.mode {
            row[8] = 0;
        }
        for row in &mut self.average {
            row[2] = 0;
        }
    }

    pub(crate) fn write_reference(
        &mut self,
        enc: &mut OdEcEnc,
        ctx: CompoundRefContexts,
        [ref0, ref1]: [i8; 2],
    ) {
        let mut blob = [[0; 3]; 16];
        for (index, &row) in ctx.0.iter().enumerate() {
            blob[index + 1] = self.reference[row][index];
        }
        ep::write_ref_frames(
            enc,
            &mut blob,
            false,
            false,
            false,
            true,
            true,
            i32::from((ref0 <= 4) != (ref1 <= 4)),
            i32::from(ref0),
            i32::from(ref1),
        );
        for (index, &row) in ctx.0.iter().enumerate() {
            self.reference[row][index] = blob[index + 1];
        }
    }

    pub(crate) fn costs(&self) -> CompoundModeCosts {
        let reference = self.reference.map(|rows| {
            rows.map(|cdf| {
                let mut costs = [0; 2];
                cost_tokens_from_cdf(&mut costs, &cdf, None);
                costs
            })
        });
        let mode = self.mode.map(|cdf| {
            let mut costs = [0; 8];
            cost_tokens_from_cdf(&mut costs, &cdf, None);
            costs
        });
        let average = self.average.map(|cdf| {
            let mut costs = [0; 2];
            cost_tokens_from_cdf(&mut costs, &cdf, None);
            costs[1]
        });
        CompoundModeCosts {
            reference,
            mode,
            average,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CompoundModeCosts {
    reference: [[[i32; 2]; 9]; 5],
    pub(crate) mode: [[i32; 8]; 8],
    pub(crate) average: [i32; 6],
}

impl CompoundModeCosts {
    pub(crate) fn reference_rate(&self, ctx: CompoundRefContexts, [ref0, ref1]: [i8; 2]) -> i32 {
        let bit =
            |index: usize, value: bool| self.reference[ctx.0[index]][index][usize::from(value)];
        if (ref0 <= 4) == (ref1 <= 4) {
            let mut rate = bit(0, false) + bit(1, ref0 == 5);
            if ref0 != 5 {
                rate += bit(2, ref1 >= 3);
                if ref1 >= 3 {
                    rate += bit(3, ref1 == 4);
                }
            }
            rate
        } else {
            let mut rate = bit(0, true)
                + bit(4, ref0 >= 3)
                + if ref0 >= 3 {
                    bit(6, ref0 == 4)
                } else {
                    bit(5, ref0 == 2)
                }
                + bit(7, ref1 == 7);
            if ref1 != 7 {
                rate += bit(8, ref1 == 6);
            }
            rate
        }
    }
}
