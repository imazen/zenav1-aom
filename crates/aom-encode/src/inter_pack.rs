//! INTER-ENCODE chunk 2, sub-step 2f (pack half): the INTER-frame block
//! mode-info writer.
//!
//! C: `pack_inter_mode_mvs` (`av1/encoder/bitstream.c:1092`) — the inter-frame
//! analogue of `write_mb_modes_kf` (`:1266`), which the port's `pack_leaf`
//! already implements for KEY frames. **Every** block of an inter frame goes
//! through this writer, intra blocks included (they take the `is_inter == 0`
//! branch and then write intra prediction modes).
//!
//! # Symbol order — VERIFIED against C, and against a real stream
//!
//! `pack_inter_mode_mvs` writes, in this exact order:
//!
//! 1. `write_inter_segment_id(..., preskip)` — nothing when segmentation is off
//! 2. `write_skip_mode` — nothing when `skip_mode_allowed == 0`
//! 3. **`write_skip`**
//! 4. `write_inter_segment_id(..., postskip)` — nothing when segmentation is off
//! 5. `write_cdef` — nothing when CDEF is off
//! 6. `write_delta_q_params` — nothing when delta-q is off
//! 7. **`write_is_inter`**
//! 8. inter branch: `write_ref_frames` → `write_inter_mode` → [`write_drl_idx`]
//!    → [MV] → [interintra] → `write_motion_mode` → [compound] →
//!    `write_mb_interp_filter`
//!
//! Note that **skip precedes is_inter**, with cdef and delta-q between them —
//! the prologue is shape-identical to the KEY writer's, and only step 7 onward
//! differs. (An earlier handoff note in `docs/inter/INTER-CHUNK2-HANDOFF.md` gave the order
//! as "is_inter → ref → mode → skip"; that is wrong, and this module follows
//! the C source.)
//!
//! Independently confirmed on a real `aomenc` stream with the instrumented
//! libaom decoder's per-symbol accounting
//! (`/root/aom-inspect/examples/inspect -a`): for the §3 zero-MV P the frame-1
//! symbol sequence is exactly `read_partition`, `read_skip_txfm`,
//! `read_is_inter_block`, `read_ref_frames` (3 binary symbols),
//! `read_inter_mode` (3 binary symbols).
//!
//! # Envelope
//!
//! This writer covers the INTER-ENCODE-ROADMAP §3 envelope: segmentation off,
//! `skip_mode_allowed = 0`, single reference (`reference_mode` SINGLE_REFERENCE),
//! `switchable_motion_mode = 0`, and simple translation. NEARMV and NEWMV
//! use the dynamic reference list. NEWMV also signals the MV delta. The tile
//! writer handles the interpolation symbol after the mode info.

use aom_dsp::entropy::enc::OdEcEnc;
use aom_dsp::entropy::partition::{
    encode_mv, write_drl_idx, write_inter_mode, write_is_inter, write_ref_frames, write_skip,
};

use crate::inter_costs::{InterFrameCdfs, NEARESTMV, NEARMV, NEWMV, SingleRefCtx};

/// One inter leaf's coded mode info, reduced to the §3 envelope.
#[derive(Clone, Copy, Debug)]
pub struct InterLeafSyntax {
    /// `mbmi->skip_txfm`.
    pub skip_txfm: i32,
    /// `is_inter_block(mbmi)` — 0 for an intra block inside the inter frame
    /// (whose intra prediction modes the caller writes after this).
    pub is_inter: i32,
    /// `mbmi->ref_frame[0]`. Only `LAST_FRAME` (1) is supported here.
    pub ref_frame0: i8,
    /// `mbmi->mode` (`NEARESTMV`/`NEARMV`/`GLOBALMV`/`NEWMV`).
    pub inter_mode: i32,
    /// `av1_mode_context_analyzer`'s result for this block+reference.
    pub mode_context: i32,
    /// Dynamic reference list data for NEARMV and NEWMV.
    pub motion: Option<InterMotionSyntax>,
}

/// The selected reference index, the CDF contexts it uses, and the coded MV delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterMotionSyntax {
    pub(crate) ref_idx: i32,
    pub(crate) count: i32,
    pub(crate) weight: [u16; 4],
    pub(crate) delta: (i32, i32),
    pub(crate) precision: i32,
}

impl InterMotionSyntax {
    pub(crate) fn drl_rate(self, mode: i32, costs: &crate::inter_costs::InterModeCosts) -> i32 {
        let start = i32::from(aom_dsp::entropy::partition::have_nearmv_in_inter_mode(mode));
        if start == 0 && mode != NEWMV && mode != crate::rdopt_mv::PredMode::NewNewMv as i32 {
            return 0;
        }
        let mut rate = 0;
        for i in start..start + 2 {
            if self.count <= i + 1 {
                break;
            }
            let i = i as usize;
            let ctx = match (self.weight[i] >= 640, self.weight[i + 1] >= 640) {
                (true, false) => 1,
                (false, false) => 2,
                _ => 0,
            };
            let bit = usize::from(self.ref_idx != i as i32 - start);
            rate += costs.drl_mode_cost0[ctx][bit];
            if bit == 0 {
                break;
            }
        }
        rate
    }
}

/// Write a regular two-reference prediction with the plain compound average.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_compound_prediction(
    enc: &mut OdEcEnc,
    cdfs: &mut InterFrameCdfs,
    info: &InterLeafSyntax,
    ref1: i8,
    second_delta: (i32, i32),
    compound_context: usize,
    reference_context: crate::inter_costs::compound::CompoundRefContexts,
    intra_inter_ctx: usize,
) {
    use aom_dsp::entropy::partition as ep;

    ep::write_is_inter(enc, &mut cdfs.intra_inter[intra_inter_ctx], false, false, 1);
    let comp_inter = cdfs
        .comp_inter
        .as_mut()
        .expect("compound needs reference-mode selection");
    aom_dsp::entropy::cdf::write_symbol(enc, 1, &mut comp_inter[compound_context], 2);
    cdfs.compound
        .write_reference(enc, reference_context, [info.ref_frame0, ref1]);
    ep::write_inter_compound_mode(
        enc,
        &mut cdfs.compound.mode[info.mode_context as usize],
        info.inter_mode,
    );
    if let Some(mv) = info.motion {
        ep::write_drl_idx(
            enc,
            &mut cdfs.drl,
            info.inter_mode,
            mv.ref_idx,
            mv.count,
            &mv.weight,
        );
        let [row, col] = &mut cdfs.nmv_components;
        ep::write_inter_block_mvs(
            enc,
            info.inter_mode,
            true,
            [mv.delta.0, second_delta.0],
            [mv.delta.1, second_delta.1],
            mv.precision,
            &mut cdfs.nmv_joints,
            row,
            col,
        );
    }
}

/// The per-block prediction contexts this writer selects CDF rows with.
#[derive(Clone, Copy, Debug, Default)]
pub struct InterLeafCtx {
    /// `av1_get_skip_txfm_context(xd)`.
    pub skip_ctx: usize,
    /// `av1_get_intra_inter_context(xd)`.
    pub intra_inter_ctx: i32,
    /// `av1_get_pred_context_single_ref_p1..p6`.
    pub single_ref: SingleRefCtx,
}

/// Write one inter-frame leaf's mode info — steps 3, 7 and 8 of
/// `pack_inter_mode_mvs` (the segmentation, skip-mode, CDEF and delta-q steps
/// are the caller's, exactly as in `pack_leaf`'s KEY path).
///
/// Mutates `inter_cdfs` and `skip_cdf` in place: each written symbol adapts its
/// CDF (`disable_cdf_update == 0` in the §3 config), so the next block sees the
/// updated distribution.
///
/// # Panics
///
/// On an invalid single-reference mode or reference, or if
/// NEARMV or NEWMV lacks its dynamic reference list data.
pub fn write_inter_leaf_mode_info(
    enc: &mut OdEcEnc,
    inter_cdfs: &mut InterFrameCdfs,
    skip_cdf: &mut [u16],
    ctx: &InterLeafCtx,
    info: &InterLeafSyntax,
) {
    // --- step 3: write_skip ---
    write_skip(enc, skip_cdf, false, info.skip_txfm);

    write_inter_leaf_prediction(enc, inter_cdfs, ctx, info, None);
}

/// Write the prediction fields after skip and any post-skip CDEF literal.
pub(crate) fn write_inter_leaf_prediction(
    enc: &mut OdEcEnc,
    inter_cdfs: &mut InterFrameCdfs,
    ctx: &InterLeafCtx,
    info: &InterLeafSyntax,
    comp_ctx: Option<usize>,
) {
    // --- step 7: write_is_inter ---
    write_is_inter(
        enc,
        &mut inter_cdfs.intra_inter[ctx.intra_inter_ctx as usize],
        false,
        false,
        info.is_inter,
    );
    if info.is_inter == 0 {
        // An intra block inside the inter frame: the caller writes
        // `write_intra_prediction_modes` next.
        return;
    }

    assert!((1..=7).contains(&info.ref_frame0));
    assert!(
        (NEARESTMV..=NEWMV).contains(&info.inter_mode),
        "inter pack envelope covers the single-reference inter modes only (got mode {})",
        info.inter_mode
    );

    if let Some(ctx) = comp_ctx
        && let Some(cdf) = &mut inter_cdfs.comp_inter
    {
        if inter_cdfs.signal_reference_mode {
            aom_dsp::entropy::cdf::write_symbol(enc, 0, &mut cdf[ctx], 2);
        } else if enc.allow_update_cdf {
            aom_dsp::entropy::cdf::update_cdf(&mut cdf[ctx], 0, 2);
        }
    }

    // --- step 8: write_ref_frames (single-reference cascade) ---
    // The blob carries each single-ref slot pre-selected by its own prediction
    // context; the writer adapts the rows it takes, so absorb them back.
    let mut blob = inter_cdfs.single_ref_blob(&ctx.single_ref);
    write_ref_frames(
        enc,
        &mut blob,
        false, // seg_ref_active
        false, // seg_skipgmv_active
        false, // reference_mode_is_select — SINGLE_REFERENCE in the §3 config
        false, // is_comp_ref_allowed
        false, // is_compound
        0,     // comp_ref_type (dead)
        i32::from(info.ref_frame0),
        -1, // ref_frame[1] = NONE
    );
    inter_cdfs.absorb_single_ref_blob(&ctx.single_ref, &blob);

    // --- step 8: write_inter_mode ---
    // Split-borrow the three CDF tables (write_inter_mode indexes each by its
    // own slice of mode_context).
    let InterFrameCdfs {
        newmv,
        zeromv,
        refmv,
        ..
    } = inter_cdfs;
    write_inter_mode(
        enc,
        newmv,
        zeromv,
        refmv,
        info.inter_mode,
        info.mode_context,
    );

    if matches!(info.inter_mode, NEWMV | NEARMV) {
        let mv = info
            .motion
            .expect("NEAR and NEW require a dynamic reference list");
        write_drl_idx(
            enc,
            &mut inter_cdfs.drl,
            info.inter_mode,
            mv.ref_idx,
            mv.count,
            &mv.weight,
        );
        if info.inter_mode == NEWMV {
            let [row, col] = &mut inter_cdfs.nmv_components;
            encode_mv(
                enc,
                &mut inter_cdfs.nmv_joints,
                row,
                col,
                mv.delta.0,
                mv.delta.1,
                mv.precision,
            );
        }
    }
}
