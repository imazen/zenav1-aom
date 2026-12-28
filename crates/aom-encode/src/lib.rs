//! The AV1 ENCODER (port of libaom v3.15.3) — mode and partition search, rate
//! control, bitstream packing, and the pre/post-processing around them.
//!
//! The crate doc used to describe only `av1_xform_quant`, which was this
//! crate's first slice; it is now 46 modules. A rough map:
//!
//! - **Search / RDO**: [`partition_pick`] (the real `av1_rd_pick_partition`;
//!   [`partition`] is its superseded NONE-vs-SPLIT skeleton), [`rd_pick`],
//!   [`intra_rd`], [`intra_uv_rd`], [`tx_search`], [`var_tx`], [`var_part`],
//!   [`palette_search`], [`intrabc_search`], [`nonrd_pickmode`], and the
//!   inter arms ([`inter_me`], [`inter_rd`], [`interp_rd`], [`inter_frame`]).
//! - **NN prunes** (libaom's ported models + weights): [`cnn_partition`],
//!   [`ab_nn_prune`], [`part4_prune`], [`prune_tx_2d`], [`hog`].
//! - **Costs**: [`mode_costs`], [`inter_costs`], [`real_costs`], [`rd`],
//!   [`curvfit_tables`].
//! - **Post-recon search**: [`pickcdef`], [`lf_search`], [`superres_select`].
//! - **Bitstream**: [`pack`], [`inter_pack`], [`obu_assemble`].
//! - **Frame-level**: [`rc`], [`speed_features`], [`resize`], [`allintra_vis`],
//!   [`noise_model`]/[`noise_fft`]/[`denoise`]/[`grain_table`].
//!
//! The per-block workhorse the original doc named is still here: `av1_xform`
//! (forward 2-D transform) + `av1_quant` (quantize + entropy-context write),
//! composed from pieces that are each bit-exact against C on their own —
//! [`aom_dsp::transform::txfm2d::av1_fwd_txfm2d`], [`aom_dsp::quant`] (fp/b,
//! flat/QM), [`aom_dsp::txb::txb_entropy_context`] — wired in the exact
//! order/params libaom uses, so a residual block maps to byte-identical
//! `(qcoeff, dqcoeff, eob, txb_entropy_ctx)`.
// Clippy policy for a bit-exact C port (see docs/DIFFERENTIAL_PLAYBOOK.md): kernels
// mirror libaom's signatures and loop shapes line for line so a differential can be
// read against the C side, and some C float idioms are NaN-sensitive.
#![allow(
    clippy::too_many_arguments,   // C kernel signatures mirrored 1:1
    clippy::needless_range_loop,  // index loops mirror the C reference line for line
    clippy::manual_memcpy,        // explicit copy loops mirror the C reference
    clippy::type_complexity,      // harness-facing tuples
    clippy::neg_cmp_op_on_partial_ord, // `!(a < b)` is not `a >= b` under NaN; the CNN mirrors C
    clippy::field_reassign_with_default, // C init-then-assign mirrors
    clippy::chunks_exact_to_as_chunks,   // `as_chunks` is not on the pinned toolchain
    clippy::collapsible_if,       // nested ifs mirror the C control flow, with C line refs between them
    clippy::manual_clamp,         // C's chained min/max: `clamp` panics on inverted bounds and differs under NaN
    clippy::manual_range_contains, // C comparison chains kept verbatim
    clippy::excessive_precision,  // NN weight tables copied verbatim from C
    clippy::while_let_loop,       // explicit `loop { let Some(..) = .. else { break } }` keeps the scheduler's exits readable
    clippy::large_enum_variant    // `SbTree` variants are the partition shapes; boxing the leaf is measured slower
)]
// The docs deliberately link implementation items that live behind the default-off
// `__internals` feature (or are `pub(crate)`): the links resolve for a harness build
// and read as plain code for a consumer. `just doc-check` runs with `-D warnings`.
#![allow(rustdoc::private_intra_doc_links)]
#![cfg_attr(not(feature = "__internals"), warn(missing_docs))]
#![forbid(unsafe_code)]

whereat::define_at_crate_info!();

/// Adapt an optional [`enough::Stop`] token to [`how_far::Pulse`] on the stack
/// without heap allocation.
pub(crate) fn with_stop_pulse<R>(
    stop: Option<&dyn enough::Stop>,
    f: impl FnOnce(Option<&dyn how_far::Pulse>) -> R,
) -> R {
    let wrapped = stop.map(how_far::StopOnly::borrowed);
    f(wrapped.as_ref().map(|w| w as &dyn how_far::Pulse))
}

/// Latching [`how_far::Pulse`] adapter. Caches the first [`enough::StopReason`]
/// observed from `inner.check()` so a one-shot/transient token stays latched
/// across post-unwind re-polls, while forwarding progress, `split()`, and
/// child `check()` policies intact so child-specific cancellation is never
/// bypassed.
pub(crate) struct LatchedPulse<P> {
    inner: P,
    fired: std::sync::atomic::AtomicBool,
    reason: std::sync::Mutex<Option<enough::StopReason>>,
}

impl<P> LatchedPulse<P> {
    pub(crate) fn new(inner: P) -> Self {
        Self {
            inner,
            fired: std::sync::atomic::AtomicBool::new(false),
            reason: std::sync::Mutex::new(None),
        }
    }
}

impl<P: enough::Stop> enough::Stop for LatchedPulse<P> {
    #[track_caller]
    fn check(&self) -> Result<(), enough::StopReason> {
        if self.fired.load(std::sync::atomic::Ordering::Acquire) {
            let reason = self
                .reason
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .unwrap_or(enough::StopReason::Cancelled);
            return Err(reason);
        }
        match self.inner.check() {
            Err(e) => {
                let mut guard = self
                    .reason
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let first = *guard.get_or_insert(e);
                drop(guard);
                self.fired.store(true, std::sync::atomic::Ordering::Release);
                Err(first)
            }
            ok => ok,
        }
    }

    fn may_stop(&self) -> bool {
        self.inner.may_stop()
    }
}

impl<P: how_far::Report> how_far::Report for LatchedPulse<P> {
    #[track_caller]
    fn advance(&self, completed: u64) {
        self.inner.advance(completed);
    }

    fn may_report(&self) -> bool {
        self.inner.may_report()
    }
}

impl<P: how_far::Pulse> how_far::Pulse for LatchedPulse<P> {
    #[track_caller]
    fn record_issue(&self, error: how_far::PlanError) {
        self.inner.record_issue(error);
    }

    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        let children = self.inner.split(execution, parts)?;
        Ok(children
            .into_iter()
            .map(|child| how_far::Child::new(LatchedChild(LatchedPulse::new(child))))
            .collect())
    }

    fn start(&self) -> Result<(), how_far::PlanError> {
        self.inner.start()
    }

    fn set_total(&self, total: how_far::Total) -> Result<(), how_far::PlanError> {
        self.inner.set_total(total)
    }

    fn share(&self) -> Result<how_far::SharedPulse, how_far::PlanError> {
        let shared = LatchedPulse::new(self.inner.share()?);
        if self.fired.load(std::sync::atomic::Ordering::Acquire) {
            let reason = self
                .reason
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .unwrap_or(enough::StopReason::Cancelled);
            *shared
                .reason
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(reason);
            shared
                .fired
                .store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(how_far::SharedPulse::new(shared))
    }
}

struct LatchedChild<'a>(LatchedPulse<how_far::Child<'a>>);

impl enough::Stop for LatchedChild<'_> {
    #[track_caller]
    fn check(&self) -> Result<(), enough::StopReason> {
        self.0.check()
    }

    fn may_stop(&self) -> bool {
        self.0.may_stop()
    }
}

impl how_far::Report for LatchedChild<'_> {
    #[track_caller]
    fn advance(&self, completed: u64) {
        self.0.advance(completed);
    }

    fn may_report(&self) -> bool {
        self.0.may_report()
    }
}

impl how_far::Pulse for LatchedChild<'_> {
    #[track_caller]
    fn record_issue(&self, error: how_far::PlanError) {
        self.0.record_issue(error);
    }

    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.0.split(execution, parts)
    }

    fn start(&self) -> Result<(), how_far::PlanError> {
        self.0.start()
    }

    fn set_total(&self, total: how_far::Total) -> Result<(), how_far::PlanError> {
        self.0.set_total(total)
    }

    fn share(&self) -> Result<how_far::SharedPulse, how_far::PlanError> {
        self.0.share()
    }
}

impl how_far::ChildPulse for LatchedChild<'_> {
    fn complete_inferred(self: Box<Self>, outcome: how_far::Outcome) {
        self.0.inner.complete_inferred(outcome);
    }

    fn complete_as(self: Box<Self>, outcome: how_far::Outcome) {
        how_far::Complete::complete_as(self.0.inner, outcome);
    }

    fn finish(self: Box<Self>, outcome: how_far::Outcome) -> Result<(), how_far::PlanError> {
        self.0.inner.finish(outcome)
    }
}

/// Wrap an optional [`how_far::Pulse`] with [`LatchedPulse`] on the stack so
/// one-shot `Stop`/`Pulse` tokens stay latched for the scope of `f` without
/// bypassing child phase cancellation policies. `None` passes `None` with
/// zero overhead.
pub(crate) fn with_latched_pulse<R>(
    pulse: Option<&dyn how_far::Pulse>,
    f: impl FnOnce(Option<&dyn how_far::Pulse>) -> R,
) -> R {
    match pulse {
        Some(p) => {
            let latched = LatchedPulse::new(p);
            f(Some(&latched))
        }
        None => f(None),
    }
}

// ---------------------------------------------------------------------------
// The still and video entry points are always available. The implementation
// modules are public under `__internals` for workspace consumers and tests.
// ---------------------------------------------------------------------------
mod inter_intra_prune;
pub mod key_frame;
mod mv_precision;
#[cfg(feature = "zencodec")]
pub mod params;
#[cfg(feature = "zenpixels")]
pub mod pixels;
#[cfg(feature = "zenpsy")]
pub mod psy_rdo;
mod tx_type_probs;
pub mod video;

#[cfg(feature = "__internals")]
macro_rules! impl_mods { ($($m:ident),* $(,)?) => { $(pub mod $m;)* }; }
#[cfg(not(feature = "__internals"))]
macro_rules! impl_mods { ($($m:ident),* $(,)?) => { $(#[allow(dead_code, unused_imports)] pub(crate) mod $m;)* }; }

impl_mods!(
    allintra_vis,
    ab_nn_prune,
    ab_nn_weights,
    border_pad,
    cnn_partition,
    denoise,
    encode_intra,
    encode_sb,
    grain_table,
    hog,
    intra_rd,
    intra_tx_nn_weights,
    intra_uv_rd,
    intrabc_search,
    compound_type,
    curvfit_tables,
    enc_misc,
    firstpass,
    frame_source,
    global_motion,
    inter_costs,
    inter_frame,
    inter_fullpel,
    inter_rd,
    interp_rd,
    inter_me,
    inter_pack,
    inter_partition,
    inter_pred_enc,
    lf_search,
    low_complexity_decode,
    mode_costs,
    noise_fft,
    noise_model,
    nonrd_idtx,
    nonrd_inter,
    nonrd_pickmode,
    obu_assemble,
    pack,
    pass2_model,
    palette_search,
    part4_nn_weights,
    part4_prune,
    partition,
    partition_pick,
    pickcdef,
    rate_model,
    ratectrl,
    ratectrl_init,
    ratectrl_pick,
    ratectrl_rate,
    ratectrl_update,
    rc,
    rd,
    rd_thresh,
    rdopt_gate,
    ref_gop,
    rdopt_model,
    rdopt_mv,
    rdopt_obmc,
    rdopt_single_state,
    rdopt_sse,
    rdopt_var_rd,
    rdopt_skip,
    rd_pick,
    real_costs,
    resize,
    speed_features,
    screen_detect,
    seq_level,
    superres_select,
    temporal_filter,
    tpl_model,
    tx_search,
    var_part,
    var_tx,
    tx_split_nn_weights,
    prune_tx_2d_nn_weights,
    prune_tx_2d,
);

mod inter_partition_weights;
mod partition_breakout;
mod rect_partition_prune;

use aom_dsp::entropy::dec::OdEcDec;
use aom_dsp::entropy::enc::OdEcEnc;
use aom_dsp::quant::{
    aom_highbd_quantize_b_adaptive_helper, aom_highbd_quantize_b_no_qmatrix,
    aom_highbd_quantize_b_qm, aom_quantize_b_adaptive_helper, aom_quantize_b_no_qmatrix,
    aom_quantize_b_qm, av1_highbd_quantize_dc, av1_highbd_quantize_fp_qm, av1_quantize_dc,
    av1_quantize_fp_qm,
};
use aom_dsp::transform::inv_txfm2d::av1_fwht4x4;
use aom_dsp::transform::txfm2d::av1_fwd_txfm2d_into;
use aom_dsp::txb::{
    CoeffCostTables, get_txb_ctx, iscan, optimize_txb_qm_scratch, optimize_txb_scratch, scan,
    txb_entropy_context, txb_high, txb_wide, write_coeffs_txb, write_coeffs_txb_full,
};

#[cfg(feature = "__internals")]
pub use root_internals::*;
#[cfg(not(feature = "__internals"))]
#[allow(unused_imports)]
pub(crate) use root_internals::*;
#[allow(unused_imports)]
pub(crate) use root_internals::{BLK_H, BLK_W, TX_H, TX_W};

#[cfg_attr(not(feature = "__internals"), allow(dead_code))]
mod root_internals {
    use super::*;

    /// Full (un-adjusted) transform width per `TX_SIZE` — the residual/coeff buffer
    /// dimensions the forward transform reads/writes before 64-point repacking.
    pub(super) const TX_W: [usize; 19] = [
        4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64,
    ];
    pub(super) const TX_H: [usize; 19] = [
        4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16,
    ];
    /// `tx_size_2d[tx_size]` — full pel count, drives `av1_get_tx_scale` (log_scale).
    const TX_SIZE_2D: [i32; 19] = [
        16, 64, 256, 1024, 4096, 32, 32, 128, 128, 512, 512, 2048, 2048, 64, 64, 256, 256, 1024,
        1024,
    ];

    /// `av1_get_tx_scale(tx_size)` = `(pels > 256) + (pels > 1024)`.
    #[inline]
    pub fn tx_scale(tx_size: usize) -> i32 {
        let pels = TX_SIZE_2D[tx_size];
        (pels > 256) as i32 + (pels > 1024) as i32
    }

    /// Which quantizer `av1_quant` dispatches to (`quant_func_list` row). The DC-only
    /// fast path (`AV1_XFORM_QUANT_DC`) is not modelled yet.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum QuantKind {
        /// `AV1_XFORM_QUANT_FP` — the fast (round-only) quantizer.
        Fp,
        /// `AV1_XFORM_QUANT_B` — the dead-zone (`zbin` + `quant`/`quant_shift`) quantizer.
        B,
        /// `AV1_XFORM_QUANT_DC` — DC-only (quantizes coefficient 0, zeroes the rest).
        Dc,
    }

    /// The `oxcf.tune_cfg` knobs the block-coefficient pipeline reads (`TuneCfg`,
    /// av1/encoder/encoder.h) — threaded from the frame config into the trellis
    /// and the tx-search distortion. `Default` = the PSNR-tune envelope (both
    /// false), byte-identical to the pre-tune path.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TuneKnobs {
        /// `tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR` (`--dist-metric=qm-psnr`,
        /// also installed by `tune=IQ`/`tune=SSIMULACRA2` via `handle_tuning`).
        /// Weights the trellis distortion by the forward QM (`av1_optimize_txb`,
        /// txb_rdopt.c:346-351) and the tx-search transform-domain distortion by
        /// [`aom_dsp::dist::block_error_qm`] (tx_search.c:1150/:1159), and forces
        /// transform-domain distortion on (`set_tx_domain_dist_params`,
        /// rdopt_utils.h:516-522).
        pub use_qm_dist_metric: bool,
        /// `tune_cfg.tuning ∈ {AOM_TUNE_IQ, AOM_TUNE_SSIMULACRA2}` — the
        /// `av1_optimize_txb` trellis `rshift = 7` (vs 5) arm (txb_rdopt.c:378-386),
        /// biasing the trellis towards keeping more coefficients.
        pub iq_tuning: bool,
    }

    /// Frame-level quantization-matrix context for one plane — `av1_setup_qmatrix`'s
    /// inputs (`av1_quantize.c:370`). When present on [`QuantParams`], the effective
    /// per-transform `qmatrix`/`iqmatrix` slices are selected INSIDE
    /// [`xform_quant`] / [`xform_quant_optimize`] per `(tx_size, tx_type)` —
    /// mirroring C, where the selection happens per transform block, not per plane
    /// (1-D / identity transforms and the flat top level 15 select no matrix).
    #[derive(Clone, Copy, Debug)]
    pub struct QmCtx {
        /// The frame `qmatrix_level_{y,u,v}` for this plane (`av1_set_quantizer`);
        /// `NUM_QM_LEVELS - 1` (15) is the flat level (selectors return `None`).
        pub qm_level: usize,
        /// Plane index (0=Y, 1=U, 2=V) — the selectors group `plane >= 1` as chroma.
        pub plane: usize,
        /// `tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR`: the trellis weights
        /// its DISTORTION by the forward matrix (C selects `qmatrix` in
        /// `av1_optimize_txb` only under this metric, txb_rdopt.c:346-351; the
        /// production default PSNR metric runs the trellis with `qmatrix = NULL`
        /// while dequant still folds `iqmatrix`). Set via
        /// [`QuantParams::with_qm_dist_metric`].
        pub use_qm_dist_metric: bool,
    }

    /// The `[dc, ac]` quantizer parameter tables (the `*_QTX` fields libaom's
    /// `MACROBLOCK_PLANE` feeds the quantizer). `zbin`/`quant_shift` are only read by
    /// [`QuantKind::B`]; `round` is the fp round for FP and the b round for B.
    #[derive(Clone, Copy, Debug)]
    pub struct QuantParams<'a> {
        /// Zero-bin thresholds `[dc, ac]` (`zbin_QTX`); read by [`QuantKind::B`] only.
        pub zbin: &'a [i16; 2],
        /// Rounding offsets `[dc, ac]`: the fp round for [`QuantKind::Fp`], the b round for [`QuantKind::B`].
        pub round: &'a [i16; 2],
        /// Quantizer multipliers `[dc, ac]` (`quant_QTX`).
        pub quant: &'a [i16; 2],
        /// Second-stage multipliers `[dc, ac]` (`quant_shift_QTX`); read by [`QuantKind::B`] only.
        pub quant_shift: &'a [i16; 2],
        /// Dequantizer step sizes `[dc, ac]` (`dequant_QTX`).
        pub dequant: &'a [i16; 2],
        /// Per-position quant matrix (`qm`) and its inverse (`iqm`), both indexed by
        /// raster position (length = block area). `None` = flat (no quant matrix).
        /// These are the PRE-SELECTED slices (kept for the kernel diff tests, which
        /// drive one explicit matrix); production QM encoding sets [`Self::qm_ctx`]
        /// instead and lets the funnel select per transform.
        pub qm: Option<&'a [u8]>,
        /// Inverse quant matrix, raster-indexed; `None` = flat. Paired with [`Self::qm`].
        pub iqm: Option<&'a [u8]>,
        /// Frame QM context: `Some` = QM-on (select per `(tx_size, tx_type)` inside
        /// the funnel), `None` = use the explicit `qm`/`iqm` slices (flat when both
        /// `None` — the default, byte-identical to the pre-QM path).
        pub qm_ctx: Option<QmCtx>,
        /// Bit depth (8/10/12). `> 8` selects the highbd (64-bit) quantizer variants;
        /// the forward transform, trellis, entropy context, and writer are all
        /// bd-independent (verified: forward output is identical for bd 8/10/12).
        pub bd: u8,
        /// `xd->lossless[segment_id]` for this block's segment (coded-lossless =>
        /// `true` for every segment at qindex 0 with zero q-deltas). When set, the
        /// forward transform is the reversible 4x4 Walsh–Hadamard ([`av1_fwht4x4`])
        /// instead of `av1_fwd_txfm2d` — libaom's `highbd_fwd_txfm_4x4`
        /// (`hybrid_fwd_txfm.c:83`) makes the same branch. Lossless forces
        /// `tx_size == TX_4X4` and `tx_type == DCT_DCT` upstream.
        pub lossless: bool,
        /// `oxcf.q_cfg.quant_b_adapt` (`--quant-b-adapt`, default false). Read ONLY
        /// by [`QuantKind::B`]: when set, the dead-zone quantizer routes through the
        /// adaptive helper ([`aom_dsp::quant::aom_quantize_b_adaptive_helper`] / highbd)
        /// instead of the plain one — the prescan-widened dead-zone + the
        /// SKIP_EOB_FACTOR_ADJUST tail. Inert for [`QuantKind::Fp`]/[`QuantKind::Dc`]
        /// (C only threads `quant_b_adapt` into `av1_quantize_b_facade`). Set via
        /// [`QuantParams::with_adaptive`].
        pub adaptive: bool,
    }

    impl<'a> QuantParams<'a> {
        /// Build the quantizer parameters for one plane from the per-qindex rows
        /// [`aom_dsp::quant::set_q_index`] selects — the bridge from `(qindex, deltas)`
        /// to [`xform_quant`].
        ///
        /// Mirrors how libaom's quantize facades read `MACROBLOCK_PLANE`:
        /// - [`QuantKind::Fp`] (`av1_quantize_fp_facade`): `quant_fp_QTX` +
        ///   `round_fp_QTX`.
        /// - [`QuantKind::B`] (`av1_quantize_b_facade`): `quant_QTX` + `round_QTX`
        ///   (+ `zbin_QTX`/`quant_shift_QTX`, threaded below for every kind).
        /// - [`QuantKind::Dc`] (`av1_quantize_dc_facade`): `quant_fp_QTX[0]` +
        ///   `round_QTX` (the facade passes the B round with the FP multiplier).
        ///
        /// `qm`/`iqm` start as `None` (flat); set them for the quant-matrix path.
        /// `lossless` is the block's segment `xd->lossless` bit (routes the forward
        /// transform to [`av1_fwht4x4`]); pass `false` for the normal path.
        pub fn from_plane_rows(
            rows: &aom_dsp::quant::PlaneQuantRows<'a>,
            kind: QuantKind,
            bd: u8,
            lossless: bool,
        ) -> Self {
            let pair = |row: &'a [i16; 8]| -> &'a [i16; 2] {
                row[..2].try_into().expect("row has 8 lanes")
            };
            let (quant, round) = match kind {
                QuantKind::Fp => (rows.quant_fp, rows.round_fp),
                QuantKind::B => (rows.quant, rows.round),
                QuantKind::Dc => (rows.quant_fp, rows.round),
            };
            QuantParams {
                zbin: pair(rows.zbin),
                round: pair(round),
                quant: pair(quant),
                quant_shift: pair(rows.quant_shift),
                dequant: pair(rows.dequant),
                qm: None,
                iqm: None,
                qm_ctx: None,
                bd,
                lossless,
                adaptive: false,
            }
        }

        /// Set `oxcf.q_cfg.quant_b_adapt` (`--quant-b-adapt`) — routes the
        /// [`QuantKind::B`] dead-zone quantizer through the adaptive helper. No-op
        /// for FP/DC kinds (C threads the flag only into `av1_quantize_b_facade`).
        #[must_use]
        pub fn with_adaptive(mut self, adaptive: bool) -> Self {
            self.adaptive = adaptive;
            self
        }

        /// Attach the frame QM context (`av1_setup_qmatrix` inputs) for this plane —
        /// the QM-on path. `qm_level == NUM_QM_LEVELS - 1` (15, the flat level) and
        /// 1-D / identity transforms still resolve to the flat quantizer per
        /// transform, exactly as C.
        pub fn with_qm(mut self, qm_level: usize, plane: usize) -> Self {
            self.qm_ctx = Some(QmCtx {
                qm_level,
                plane,
                use_qm_dist_metric: false,
            });
            self
        }

        /// Mark the QM-PSNR distortion metric on an attached frame QM context
        /// (`tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR`): the trellis then
        /// weights its distortion by the forward matrix (see [`QmCtx`]). A no-op
        /// without [`Self::with_qm`] — exactly C, where `av1_get_qmatrix` resolves
        /// the flat NULL matrix when QM is off (`av1_use_qmatrix` false loads the
        /// `NUM_QM_LEVELS - 1` seg matrices, quant_common.c:243/:256), so the
        /// QM-PSNR metric degrades to unweighted distortion.
        pub fn with_qm_dist_metric(mut self) -> Self {
            if let Some(cx) = &mut self.qm_ctx {
                cx.use_qm_dist_metric = true;
            }
            self
        }
    }

    /// Resolve the effective per-transform QM slices — `av1_setup_qmatrix`
    /// (`av1_quantize.c:370`): with a frame QM context, select forward+inverse for
    /// `(level, plane, tx_size, tx_type)` (both `None` for 1-D/identity transforms
    /// and the flat level); without one, pass through the explicit pre-selected
    /// slices (the kernel-diff path / flat default).
    fn resolve_qm<'a>(
        qp: &QuantParams<'a>,
        tx_size: usize,
        tx_type: usize,
    ) -> (Option<&'a [u8]>, Option<&'a [u8]>) {
        match qp.qm_ctx {
            Some(cx) => (
                aom_dsp::quant::qmatrix(cx.qm_level, cx.plane, tx_size, tx_type),
                aom_dsp::quant::iqmatrix(cx.qm_level, cx.plane, tx_size, tx_type),
            ),
            None => (qp.qm, qp.iqm),
        }
    }

    /// Output of [`xform_quant`]: the quantized block plus the propagated context.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct XformQuantResult {
        /// Forward-transform coefficients (pre-quantization), raster order.
        pub coeff: Vec<i32>,
        /// Quantized levels, raster order.
        pub qcoeff: Vec<i32>,
        /// Dequantized coefficients, raster order — what reconstruction inverse-transforms.
        pub dqcoeff: Vec<i32>,
        /// End of block: scan positions up to and including the last nonzero level (`0` = all-zero txb).
        pub eob: u16,
        /// `cul_level | dc_sign << 3` — the `ENTROPY_CONTEXT` byte this txb writes to its above/left neighbours.
        pub txb_entropy_ctx: u8,
    }

    /// Reusable per-transform-block buffers for [`xform_quant_into`] and
    /// [`xform_quant_optimize_split_into`] — the encode-side twin of the decoder's
    /// [`aom_dsp::recon::ReconScratch`].
    ///
    /// Every buffer is filled with `clear()` + `resize(n, 0)`, which writes exactly
    /// the zeros the `vec![0i32; n]` it replaces wrote, so a live scratch is
    /// byte-identical to a fresh allocation **by construction**. What is removed is
    /// the malloc/free pair, and the tx-type search runs one of these per candidate
    /// type per transform block.
    ///
    /// The `memset` is deliberately KEPT even though all three buffers are provably
    /// overwritten in full by their producers (`av1_fwd_txfm2d_into` writes every
    /// `coeff[..full]`; every quantizer this dispatches to opens with
    /// `qcoeff[..n].fill(0); dqcoeff[..n].fill(0)`, and the SIMD `quantize_fp`
    /// kernel stores all `n/8` chunks of both). A variant that skipped the re-zero
    /// was built and measured on 2026-08-02: **it landed inside the control band**
    /// (16 interleaved rounds, −3.34 % vs −2.40 % against the same baseline, the
    /// two arms within each other's spread), so the safer form — identical by
    /// construction, no reasoning about dead bytes — is what ships. See
    /// `benchmarks/encoder_alloc_scratch_2026-08-02.md`.
    ///
    /// Gate 3: `xform_quant` (5.87 %), `av1_fwd_txfm2d` (7.62 %) and the drop glue
    /// of the `Vec`s they returned (3.23 %) were together 16.7 % of the encoder
    /// re-profile's allocator/memset class (`benchmarks/encoder_hotspot_reprofile_2026-08-02.alloc_callers.tsv`).
    #[derive(Default, Clone, Debug)]
    pub struct XformQuantScratch {
        /// Forward-transform coefficients (`TX_W * TX_H`).
        pub coeff: Vec<i32>,
        /// Quantized coefficients (`av1_get_max_eob`).
        pub qcoeff: Vec<i32>,
        /// Dequantized coefficients (`av1_get_max_eob`).
        pub dqcoeff: Vec<i32>,
        /// The forward transform's own column-pass buffer.
        pub fwd: aom_dsp::transform::txfm2d::FwdTxfmScratch,
        /// The trellis's padded levels map (`TX_PAD_2D`). `txb_init_levels`
        /// overwrites every byte the trellis reads (C declares it uninitialized),
        /// so this is grow-only — it removes a 1.3 KB memset per `optimize_txb`
        /// call from the RD walk. Shared with `cost_coeffs_txb_scratch`, which
        /// has the same write-before-read contract.
        pub levels: Vec<u8>,
        /// `cost_coeffs_txb`'s coefficient-context map (`32 * 32` i8).
        /// `get_nz_map_contexts` writes exactly the `scan[i]`, `i < eob` entries
        /// the rate loop reads (C declares it uninitialized), so this is
        /// grow-only like `levels` — it removes a 1 KB memset per
        /// per-candidate rate evaluation in the tx-type search.
        pub cost_ctx: Vec<i8>,
        /// The inverse transform's row-pass / input-expansion scratch for the
        /// `if (*eob) av1_inverse_transform_block` that follows quantize on the
        /// encode path (see `InvTxfmScratch`: fully rewritten before every read).
        pub inv: aom_dsp::transform::inv_txfm2d::InvTxfmScratch,
    }

    /// Scalar half of [`xform_quant`]'s result when the coefficient buffers stay in
    /// a caller-owned [`XformQuantScratch`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct XformQuantSummary {
        /// End of block: scan positions up to and including the last nonzero level (`0` = all-zero txb).
        pub eob: u16,
        /// `cul_level | dc_sign << 3` — the `ENTROPY_CONTEXT` byte this txb writes to its above/left neighbours.
        pub txb_entropy_ctx: u8,
    }

    /// `av1_xform_quant` for a single (bd=8) transform block: forward-transform the
    /// `residual` (full `TX_W*TX_H`, row-major, stride `TX_W`), quantize with `kind`,
    /// and (unless `use_optimize_b`, which defers to the trellis) write the neighbour
    /// entropy context. Returns byte-identical output to libaom's `av1_xform` +
    /// `av1_quant`.
    pub fn xform_quant(
        residual: &[i16],
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp: &QuantParams,
        use_optimize_b: bool,
    ) -> XformQuantResult {
        let mut s = XformQuantScratch::default();
        let sum = xform_quant_into(residual, tx_size, tx_type, kind, qp, use_optimize_b, &mut s);
        // `xform_quant_into` now keeps the scratch Vecs grow-only; the result
        // contract is the exact lengths (`coeff` = TX_W*TX_H, `qcoeff`/`dqcoeff`
        // = av1_get_max_eob) — truncate restores it at zero cost.
        let full = TX_W[tx_size] * TX_H[tx_size];
        let n = txb_wide(tx_size) * txb_high(tx_size);
        s.coeff.truncate(full);
        s.qcoeff.truncate(n);
        s.dqcoeff.truncate(n);
        XformQuantResult {
            coeff: s.coeff,
            qcoeff: s.qcoeff,
            dqcoeff: s.dqcoeff,
            eob: sum.eob,
            txb_entropy_ctx: sum.txb_entropy_ctx,
        }
    }

    /// [`xform_quant`] with caller-owned coefficient buffers. Byte-identical
    /// output; see [`XformQuantScratch`].
    #[allow(clippy::too_many_arguments)]
    pub fn xform_quant_into(
        residual: &[i16],
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp: &QuantParams,
        use_optimize_b: bool,
        scratch: &mut XformQuantScratch,
    ) -> XformQuantSummary {
        let full = TX_W[tx_size] * TX_H[tx_size];
        assert_eq!(residual.len(), full, "residual must be full TX_W*TX_H");
        let n_coeffs = txb_wide(tx_size) * txb_high(tx_size); // == av1_get_max_eob
        let log_scale = tx_scale(tx_size);
        let sc = scan(tx_size, tx_type);

        // av1_xform: forward 2-D transform into a full-size buffer (64-point sizes
        // repack their valid area into the first n_coeffs entries in-place). For a
        // coded-lossless block libaom's `highbd_fwd_txfm_4x4` (hybrid_fwd_txfm.c:83)
        // swaps the DCT for the reversible 4x4 Walsh–Hadamard; lossless forces
        // TX_4X4 (== 0) and DCT_DCT (== 0) upstream, so this is the only tx here.
        // `clear` + `resize(_, 0)` reproduces the `vec![0i32; n]` these three
        // replace element for element (see `XformQuantScratch`).
        let XformQuantScratch {
            coeff,
            qcoeff,
            dqcoeff,
            fwd,
            ..
        } = scratch;
        // GROW-ONLY, not clear-and-refill — and `resize` alone does NOT give that:
        // it truncates when the buffer is longer than requested, so alternating
        // tx sizes bounce the length and re-zero the grown tail on every larger
        // tx. Instead the Vec keeps its largest-ever length and each consumer
        // gets the exact live slice — the zero fill runs only on genuine first
        // growth.
        //
        // Skipping the refill is sound because every element these buffers hand
        // on is written before it is read, which KB-PERF-2 established rather
        // than assumed: `av1_fwd_txfm2d` writes every `coeff[..full]`, and all
        // twelve quantizer variants open by filling `qcoeff[..n]` /
        // `dqcoeff[..n]`. Downstream readers that need a length contract get
        // `&vec[..n]` at the call site; index-bounded readers (cost/dist/
        // inverse-transform) are agnostic to the longer Vec len.
        if coeff.len() < full {
            coeff.resize(full, 0);
        }
        let coeff = &mut coeff[..full];
        if qp.lossless {
            debug_assert_eq!(tx_size, 0, "lossless forces TX_4X4");
            debug_assert_eq!(tx_type, 0, "lossless forces DCT_DCT");
            av1_fwht4x4(residual, coeff, TX_W[tx_size]);
        } else {
            av1_fwd_txfm2d_into(residual, coeff, TX_W[tx_size], tx_type, tx_size, fwd);
        }

        // av1_quant: quantize the valid coefficient block.
        if qcoeff.len() < n_coeffs {
            qcoeff.resize(n_coeffs, 0);
        }
        if dqcoeff.len() < n_coeffs {
            dqcoeff.resize(n_coeffs, 0);
        }
        let (qcoeff, dqcoeff) = (&mut qcoeff[..n_coeffs], &mut dqcoeff[..n_coeffs]);
        let src = &coeff[..n_coeffs];
        let hbd = qp.bd > 8;
        // av1_setup_qmatrix: per-(tx_size, tx_type) QM selection (QM-off / explicit
        // slices pass through unchanged — byte-identical to the pre-QM path).
        let (qm_sel, iqm_sel) = resolve_qm(qp, tx_size, tx_type);
        let eob = match (kind, qm_sel, iqm_sel, hbd) {
            // --quant-b-adapt: the dead-zone "b" quantizer routes through the
            // adaptive helper (av1_quantize_b_facade's use_quant_b_adapt arm); qm_sel
            // /iqm_sel carry the per-transform QM (None = flat). FP/DC unaffected.
            (QuantKind::B, _, _, true) if qp.adaptive => aom_highbd_quantize_b_adaptive_helper(
                qp.zbin,
                qp.round,
                qp.quant,
                qp.quant_shift,
                qp.dequant,
                log_scale,
                qm_sel,
                iqm_sel,
                sc,
                src,
                qcoeff,
                dqcoeff,
            ),
            (QuantKind::B, _, _, false) if qp.adaptive => aom_quantize_b_adaptive_helper(
                qp.zbin,
                qp.round,
                qp.quant,
                qp.quant_shift,
                qp.dequant,
                log_scale,
                qm_sel,
                iqm_sel,
                sc,
                src,
                qcoeff,
                dqcoeff,
            ),
            (QuantKind::Fp, Some(qm), Some(iqm), false) => av1_quantize_fp_qm(
                qp.round, qp.quant, qp.dequant, log_scale, qm, iqm, sc, src, qcoeff, dqcoeff,
            ),
            (QuantKind::Fp, Some(qm), Some(iqm), true) => av1_highbd_quantize_fp_qm(
                qp.round, qp.quant, qp.dequant, log_scale, qm, iqm, sc, src, qcoeff, dqcoeff,
            ),
            // The hottest quantizer (speed-0 search path): SIMD-dispatched, bit-
            // identical to the scalar port at every tier (quantize_fp_simd_diff);
            // AOM_FORCE_SCALAR pins it back to the transcription.
            (QuantKind::Fp, _, _, false) => {
                aom_dsp::quant::simd::av1_quantize_fp_no_qmatrix_dispatch(
                    qp.quant,
                    qp.dequant,
                    qp.round,
                    log_scale,
                    sc,
                    iscan(tx_size, tx_type),
                    src,
                    qcoeff,
                    dqcoeff,
                )
            }
            (QuantKind::Fp, _, _, true) => {
                aom_dsp::quant::simd::av1_highbd_quantize_fp_no_qmatrix_dispatch(
                    qp.quant, qp.dequant, qp.round, log_scale, sc, src, qcoeff, dqcoeff,
                )
            }
            (QuantKind::B, Some(qm), Some(iqm), false) => aom_quantize_b_qm(
                qp.zbin,
                qp.round,
                qp.quant,
                qp.quant_shift,
                qp.dequant,
                log_scale,
                qm,
                iqm,
                sc,
                src,
                qcoeff,
                dqcoeff,
            ),
            (QuantKind::B, Some(qm), Some(iqm), true) => aom_highbd_quantize_b_qm(
                qp.zbin,
                qp.round,
                qp.quant,
                qp.quant_shift,
                qp.dequant,
                log_scale,
                qm,
                iqm,
                sc,
                src,
                qcoeff,
                dqcoeff,
            ),
            (QuantKind::B, _, _, false) => aom_quantize_b_no_qmatrix(
                qp.zbin,
                qp.round,
                qp.quant,
                qp.quant_shift,
                qp.dequant,
                log_scale,
                sc,
                iscan(tx_size, tx_type),
                src,
                qcoeff,
                dqcoeff,
            ),
            (QuantKind::B, _, _, true) => aom_highbd_quantize_b_no_qmatrix(
                qp.zbin,
                qp.round,
                qp.quant,
                qp.quant_shift,
                qp.dequant,
                log_scale,
                sc,
                iscan(tx_size, tx_type),
                src,
                qcoeff,
                dqcoeff,
            ),
            // DC-only: the DC scalars (quant[0]/dequant[0]); qm/iqm handled internally.
            (QuantKind::Dc, qm, iqm, false) => av1_quantize_dc(
                qp.round,
                qp.quant[0],
                qp.dequant[0],
                log_scale,
                qm,
                iqm,
                src,
                qcoeff,
                dqcoeff,
            ),
            (QuantKind::Dc, qm, iqm, true) => av1_highbd_quantize_dc(
                qp.round,
                qp.quant[0],
                qp.dequant[0],
                log_scale,
                qm,
                iqm,
                src,
                qcoeff,
                dqcoeff,
            ),
        };

        // av1_quant tail: entropy ctx is deferred to optimize_b when it will run.
        let txb_entropy_ctx = if use_optimize_b {
            0
        } else {
            txb_entropy_context(qcoeff, tx_size, tx_type, eob as usize)
        };

        XformQuantSummary {
            eob,
            txb_entropy_ctx,
        }
    }

    /// Neighbour entropy contexts + plane geometry for `get_txb_ctx` (the block's
    /// above/left `ENTROPY_CONTEXT` bytes; each is `cul_level | dc_sign<<3`).
    #[derive(Clone, Copy, Debug)]
    pub struct BlockContext<'a> {
        /// Above `ENTROPY_CONTEXT` bytes for the plane, one per 4x4 column.
        pub above: &'a [i8],
        /// Left `ENTROPY_CONTEXT` bytes for the plane, one per 4x4 row.
        pub left: &'a [i8],
        /// Plane index: `0` = Y, `1` = U, `2` = V.
        pub plane: usize,
        /// Plane block size (BlockSize discriminant).
        pub plane_bsize: usize,
    }

    /// RD inputs for the coefficient trellis (`av1_optimize_b`).
    #[derive(Clone, Copy)]
    pub struct OptimizeInputs<'a> {
        /// Coefficient cost tables derived from the frame's current CDFs.
        pub cost: &'a CoeffCostTables<'a>,
        /// Rate-distortion multiplier (`x->rdmult`).
        pub rdmult: i64,
        /// `oxcf.sharpness` (0..=7): biases the trellis toward keeping levels.
        pub sharpness: i32,
    }

    /// Output of [`xform_quant_optimize`]: the final (trellis-optimized) block.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct XformQuantOptResult {
        /// Forward-transform coefficients (pre-quantization) — the transform-domain
        /// distortion reference `dist_block_tx_domain` compares `dqcoeff` against.
        pub coeff: Vec<i32>,
        /// Quantized levels, raster order.
        pub qcoeff: Vec<i32>,
        /// Dequantized coefficients, raster order — what reconstruction inverse-transforms.
        pub dqcoeff: Vec<i32>,
        /// End of block: scan positions up to and including the last nonzero level (`0` = all-zero txb).
        pub eob: u16,
        /// `cul_level | dc_sign << 3` — the `ENTROPY_CONTEXT` byte this txb writes to its above/left neighbours.
        pub txb_entropy_ctx: u8,
        /// Total coefficient rate (the trellis result, or the skip-txb cost at eob 0).
        pub rate: i32,
        /// The `get_txb_ctx` result — the contexts the coefficient writer also needs.
        pub txb_skip_ctx: usize,
        /// DC-sign context from `get_txb_ctx` (0..=2).
        pub dc_sign_ctx: usize,
    }

    /// The full speed-0 block coefficient pipeline: `av1_xform_quant` (with
    /// `use_optimize_b`) + `get_txb_ctx` + `av1_optimize_b` (the trellis) + the final
    /// entropy-context write. Returns the trellis-optimized block byte-identical to
    /// libaom. At `eob == 0` the trellis is skipped and the rate is `av1_cost_skip_txb`
    /// (the `txb_skip` = 1 cost), matching `av1_optimize_b`'s early return.
    pub fn xform_quant_optimize(
        residual: &[i16],
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp: &QuantParams,
        bctx: &BlockContext,
        opt: &OptimizeInputs,
    ) -> XformQuantOptResult {
        xform_quant_optimize_split(residual, tx_size, tx_type, kind, qp, qp, bctx, opt)
    }

    /// [`xform_quant_optimize`] with the quantizer's and the trellis's quant-matrix
    /// sources given SEPARATELY — the two are genuinely independent in libaom:
    ///
    /// - `av1_quant` reads the matrices off the **`QUANT_PARAM` block**
    ///   (`av1_quantize_{fp,b}_facade`'s `qm_ptr != NULL && iqm_ptr != NULL` branch,
    ///   `av1_quantize.c`), which `av1_setup_quant` NULLs on every call
    ///   (`encodemb.c:367-368`);
    /// - `av1_optimize_txb` selects its own straight off the **frame** state,
    ///   `av1_get_iqmatrix(&cpi->common.quant_params, ...)` (`txb_rdopt.c:344-349`),
    ///   so no `av1_setup_quant` can take them away from it.
    ///
    /// They coincide on every path that calls `av1_setup_qmatrix` last, which is why
    /// [`xform_quant_optimize`] passes one `QuantParams` for both. They DIVERGE where
    /// C re-runs `av1_setup_quant` after the matrix was installed — in the intra
    /// tx-type search that is `skip_trellis_opt_based_on_satd`
    /// (`tx_search.c:2001-2006`, reachable at ALLINTRA speed >= 4), after which the
    /// candidate quantizes flat while the trellis still folds the inverse matrix.
    ///
    /// `qp_quant` supplies everything else (rows, bd, lossless, kind tables);
    /// `qp_trellis` is read ONLY for its quant-matrix selection.
    #[allow(clippy::too_many_arguments)]
    pub fn xform_quant_optimize_split(
        residual: &[i16],
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp_quant: &QuantParams,
        qp_trellis: &QuantParams,
        bctx: &BlockContext,
        opt: &OptimizeInputs,
    ) -> XformQuantOptResult {
        let mut s = XformQuantScratch::default();
        let sum = xform_quant_optimize_split_into(
            residual, tx_size, tx_type, kind, qp_quant, qp_trellis, bctx, opt, &mut s,
        );
        // Grow-only scratch Vecs (see `xform_quant`) — truncate restores the
        // exact-length result contract at zero cost.
        let full = TX_W[tx_size] * TX_H[tx_size];
        let n = txb_wide(tx_size) * txb_high(tx_size);
        s.coeff.truncate(full);
        s.qcoeff.truncate(n);
        s.dqcoeff.truncate(n);
        XformQuantOptResult {
            coeff: s.coeff,
            qcoeff: s.qcoeff,
            dqcoeff: s.dqcoeff,
            eob: sum.eob,
            txb_entropy_ctx: sum.txb_entropy_ctx,
            rate: sum.rate,
            txb_skip_ctx: sum.txb_skip_ctx,
            dc_sign_ctx: sum.dc_sign_ctx,
        }
    }

    /// Scalar half of [`xform_quant_optimize_split`]'s result when the coefficient
    /// buffers stay in a caller-owned [`XformQuantScratch`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct XformQuantOptSummary {
        /// End of block: scan positions up to and including the last nonzero level (`0` = all-zero txb).
        pub eob: u16,
        /// `cul_level | dc_sign << 3` — the `ENTROPY_CONTEXT` byte this txb writes to its above/left neighbours.
        pub txb_entropy_ctx: u8,
        /// Total coefficient rate in 1/1024-bit units (the trellis result, or the skip-txb cost at eob 0).
        pub rate: i32,
        /// Txb-skip context from `get_txb_ctx` (0..=12).
        pub txb_skip_ctx: usize,
        /// DC-sign context from `get_txb_ctx` (0..=2).
        pub dc_sign_ctx: usize,
    }

    /// Temporary instrumentation: dump per-call-site trellis counters when
    /// `AOM_TRELLIS_CALLS` is set.
    #[cfg(feature = "__internals")]
    pub fn dump_trellis_calls() {
        let counts = TRELLIS_CALLS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let Some(counts) = counts else { return };
        let mut rows: Vec<_> = counts.into_iter().collect();
        rows.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
        for (site, count) in rows {
            aom_dsp::trace_out!("TRELLIS_CALLS {count:>10} {site}");
        }
    }

    static TRELLIS_CALLS: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> =
        std::sync::Mutex::new(None);

    /// [`xform_quant_optimize_split`] with caller-owned coefficient buffers.
    /// Byte-identical output; see [`XformQuantScratch`].
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn xform_quant_optimize_split_into(
        residual: &[i16],
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp_quant: &QuantParams,
        qp_trellis: &QuantParams,
        bctx: &BlockContext,
        opt: &OptimizeInputs,
        scratch: &mut XformQuantScratch,
    ) -> XformQuantOptSummary {
        let qp = qp_quant;
        // av1_xform_quant with use_optimize_b: quantize but defer the entropy ctx.
        let eob = xform_quant_into(residual, tx_size, tx_type, kind, qp, true, scratch).eob;

        // get_txb_ctx: neighbour contexts -> (txb_skip_ctx, dc_sign_ctx).
        let (txb_skip_ctx, dc_sign_ctx) =
            get_txb_ctx(bctx.plane_bsize, tx_size, bctx.plane, bctx.above, bctx.left);
        let txb_skip_ctx = txb_skip_ctx as usize;
        let dc_sign_ctx = dc_sign_ctx as usize;

        if aom_dsp::trace_on!(aom_dsp::trace::Trace::TrellisCalls) {
            let loc = std::panic::Location::caller();
            let site = format!("{}:{}", loc.file(), loc.line());
            let trellis_site = (eob != 0).then(|| format!("{site} TRELLIS"));
            let mut g = TRELLIS_CALLS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let m = g.get_or_insert_with(std::collections::HashMap::new);
            let total = m.entry(site).or_insert(0);
            *total = total.saturating_add(1);
            if let Some(site) = trellis_site {
                let trellis = m.entry(site).or_insert(0);
                *trellis = trellis.saturating_add(1);
            }
        }

        // av1_optimize_b: eob 0 -> skip-txb cost; else run the trellis.
        if eob == 0 {
            let rate = opt.cost.txb_skip[txb_skip_ctx * 2 + 1];
            return XformQuantOptSummary {
                eob: 0,
                txb_entropy_ctx: 0,
                rate,
                txb_skip_ctx,
                dc_sign_ctx,
            };
        }

        let dequant = [qp.dequant[0], qp.dequant[1]];
        let sc = scan(tx_size, tx_type);
        scratch.levels.resize(aom_dsp::txb::TX_PAD_2D, 0);
        let XformQuantScratch {
            coeff,
            qcoeff,
            dqcoeff,
            levels,
            ..
        } = scratch;
        // Fixed-extent binding: the trellis indexes `levels` through
        // `padded_idx` on EVERY coefficient — a `&mut [u8]` slice would carry a
        // bounds check per access that the `[u8; TX_PAD_2D]` array type removes.
        let levels: &mut [u8; aom_dsp::txb::TX_PAD_2D] = levels.as_mut_slice().try_into().unwrap();
        // `xform_quant_into` leaves the scratch Vecs grow-only now — slice each to
        // the live coefficient count; the trellis's reads/writes are all
        // scan-indexed below `n_coeffs`.
        let n_coeffs = txb_wide(tx_size) * txb_high(tx_size);
        let (qcoeff, dqcoeff) = (&mut qcoeff[..n_coeffs], &mut dqcoeff[..n_coeffs]);
        let tcoeff = &coeff[..n_coeffs];
        // Same av1_setup_qmatrix selection the quantize above used — the trellis
        // (optimize_txb_qm's get_dqv) must fold the SAME per-position inverse.
        //
        // The trellis DISTORTION qm mirrors C's `av1_optimize_txb` (txb_rdopt.c:
        // 346-351): the forward matrix is selected there ONLY under `dist_metric
        // == AOM_DIST_METRIC_QM_PSNR` (`--dist-metric=qm-psnr`, installed by
        // tune=IQ / SSIMULACRA2 — [`QmCtx::use_qm_dist_metric`]). On the
        // production QM path with the default PSNR metric the trellis distortion
        // is UNWEIGHTED (`qmatrix = NULL` in C), while the dequant still folds
        // the inverse matrix. The explicit-slice path (`qp.qm`/`qp.iqm`,
        // kernel-diff tests) keeps weighting the distortion — it models the
        // QM_PSNR arm the C shim oracle validates.
        let (qm_sel, iqm_sel) = resolve_qm(qp_trellis, tx_size, tx_type);
        let trellis_dist_qm = match qp_trellis.qm_ctx {
            Some(cx) if cx.use_qm_dist_metric => qm_sel,
            Some(_) => None,
            None => qm_sel,
        };
        let res = match (trellis_dist_qm, iqm_sel) {
            (qm, Some(iqm)) => optimize_txb_qm_scratch(
                tx_size,
                tx_type,
                qcoeff,
                dqcoeff,
                tcoeff,
                eob as usize,
                dequant,
                opt.rdmult,
                dc_sign_ctx,
                txb_skip_ctx,
                opt.sharpness,
                sc,
                opt.cost,
                iqm,
                qm,
                levels,
            ),
            _ => optimize_txb_scratch(
                tx_size,
                tx_type,
                qcoeff,
                dqcoeff,
                tcoeff,
                eob as usize,
                dequant,
                opt.rdmult,
                dc_sign_ctx,
                txb_skip_ctx,
                opt.sharpness,
                sc,
                opt.cost,
                levels,
            ),
        };

        // Trellis tail: entropy ctx from the *optimized* qcoeff / eob.
        let txb_entropy_ctx = txb_entropy_context(qcoeff, tx_size, tx_type, res.eob);
        XformQuantOptSummary {
            eob: res.eob as u16,
            txb_entropy_ctx,
            rate: res.rate,
            txb_skip_ctx,
            dc_sign_ctx,
        }
    }

    /// Encode a residual block all the way to entropy-coded coefficient bytes: the
    /// full speed-0 path ([`xform_quant_optimize`]) followed by `av1_write_coeffs_txb`
    /// on the range coder. `enc` accumulates the bitstream (call `enc.done()` for the
    /// bytes); `cdfs` is the coefficient-CDF arena (`CDF_ARENA_LEN` u16), adapted in
    /// place when `allow_update_cdf`. Returns the optimized block (its qcoeff is what
    /// was written). `av1_write_tx_type` (plane-0 tx_type) is out of scope, matching
    /// the writer. `plane_type` is `0` for luma (`plane == 0`), else `1`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_block_coeffs(
        residual: &[i16],
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp: &QuantParams,
        bctx: &BlockContext,
        opt: &OptimizeInputs,
        allow_update_cdf: bool,
        enc: &mut OdEcEnc,
        cdfs: &mut [u16],
    ) -> XformQuantOptResult {
        let r = xform_quant_optimize(residual, tx_size, tx_type, kind, qp, bctx, opt);
        let plane_type = (bctx.plane > 0) as usize;
        write_coeffs_txb(
            enc,
            cdfs,
            &r.qcoeff,
            r.eob as usize,
            tx_size,
            tx_type,
            plane_type,
            r.txb_skip_ctx,
            r.dc_sign_ctx,
            allow_update_cdf,
        );
        r
    }

    /// Luma `tx_type` signaling context — what the encoder's mbmi/frame state supplies
    /// to `av1_write_tx_type` (mode, filter-intra, inter/reduced flags, and the
    /// qindex/skip/segment gate that permits transmission).
    #[derive(Clone, Copy, Debug)]
    pub struct TxTypeContext {
        /// Block is inter-coded (`false` throughout the KEY-frame envelope).
        pub is_inter: bool,
        /// `reduced_tx_set_used`: the frame restricts transform types to the reduced set.
        pub reduced: bool,
        /// Block uses filter-intra; the tx type is then derived from [`Self::fi_mode`].
        pub use_filter_intra: bool,
        /// Filter-intra mode (meaningful only when [`Self::use_filter_intra`]).
        pub fi_mode: usize,
        /// Luma intra prediction mode — the `intra_dir` the ext-tx CDF is indexed by.
        pub mode: usize,
        /// Whether the tx type is transmitted at all: `qindex > 0 && !skip && segment allows` (`av1_write_tx_type`'s gate).
        pub signal_gate: bool,
    }

    /// Like [`encode_block_coeffs`] but emits the *complete* txb bitstream: the luma
    /// `tx_type` (via `write_coeffs_txb_full`) is written between the txb_skip flag and
    /// the coefficients, matching `av1_write_coeffs_txb`. `ext_tx_cdf` is the
    /// caller-selected ext-tx CDF slot (adapted in place, only touched for luma).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_block_coeffs_full(
        residual: &[i16],
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp: &QuantParams,
        bctx: &BlockContext,
        opt: &OptimizeInputs,
        ttx: &TxTypeContext,
        allow_update_cdf: bool,
        enc: &mut OdEcEnc,
        cdfs: &mut [u16],
        ext_tx_cdf: &mut [u16],
    ) -> XformQuantOptResult {
        let r = xform_quant_optimize(residual, tx_size, tx_type, kind, qp, bctx, opt);
        let plane_type = (bctx.plane > 0) as usize;
        write_coeffs_txb_full(
            enc,
            cdfs,
            ext_tx_cdf,
            &r.qcoeff,
            r.eob as usize,
            tx_size,
            tx_type,
            plane_type,
            r.txb_skip_ctx,
            r.dc_sign_ctx,
            allow_update_cdf,
            ttx.is_inter,
            ttx.reduced,
            ttx.use_filter_intra,
            ttx.fi_mode,
            ttx.mode,
            ttx.signal_gate,
        );
        r
    }

    // block_size_wide / block_size_high (pixels) for BLOCK_SIZES_ALL.
    pub(super) const BLK_W: [usize; 22] = [
        4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64, 128, 128, 4, 16, 8, 32, 16, 64,
    ];
    pub(super) const BLK_H: [usize; 22] = [
        4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64, 128, 64, 128, 16, 4, 32, 8, 64, 16,
    ];
    // tx_size_wide_unit / high_unit (units of 4-pel MI).
    const TXU_W: [usize; 19] = [1, 2, 4, 8, 16, 1, 2, 2, 4, 4, 8, 8, 16, 1, 4, 2, 8, 4, 16];
    const TXU_H: [usize; 19] = [1, 2, 4, 8, 16, 2, 1, 4, 2, 8, 4, 16, 8, 4, 1, 8, 2, 16, 4];

    /// The per-plane above/left `ENTROPY_CONTEXT` arrays after a coding block, for
    /// verification / propagation to the next block.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct BlockContexts {
        /// Above `ENTROPY_CONTEXT` bytes for the plane, one per 4x4 column.
        pub above: Vec<i8>,
        /// Left `ENTROPY_CONTEXT` bytes for the plane, one per 4x4 row.
        pub left: Vec<i8>,
    }

    /// Encode one plane of a coding block: iterate its transform blocks in raster
    /// order (`av1_foreach_transformed_block_in_plane`), threading the above/left
    /// `ENTROPY_CONTEXT` arrays — each txb reads its neighbour context via
    /// `get_txb_ctx`, then fills its footprint with its own `txb_entropy_context`
    /// byte (`av1_set_entropy_contexts`, interior case). `txb_residuals` supplies one
    /// contiguous residual per txb in raster order. Uniform `tx_size` tiling only
    /// (the tx must divide `plane_bsize` evenly); frame-edge clipping is not modelled.
    /// The coefficient bytes accumulate in `enc`; returns the final contexts.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_coding_block_plane(
        txb_residuals: &[&[i16]],
        plane_bsize: usize,
        tx_size: usize,
        tx_type: usize,
        kind: QuantKind,
        qp: &QuantParams,
        opt: &OptimizeInputs,
        ttx: &TxTypeContext,
        plane: usize,
        allow_update_cdf: bool,
        enc: &mut OdEcEnc,
        cdfs: &mut [u16],
        ext_tx_cdf: &mut [u16],
    ) -> BlockContexts {
        let uw = BLK_W[plane_bsize] >> 2;
        let uh = BLK_H[plane_bsize] >> 2;
        let txw = TXU_W[tx_size];
        let txh = TXU_H[tx_size];
        assert!(
            uw.is_multiple_of(txw) && uh.is_multiple_of(txh),
            "tx_size must tile plane_bsize evenly"
        );
        let mut above = vec![0i8; uw];
        let mut left = vec![0i8; uh];

        let mut idx = 0;
        let mut blk_row = 0;
        while blk_row < uh {
            let mut blk_col = 0;
            while blk_col < uw {
                let cul = {
                    let bctx = BlockContext {
                        above: &above[blk_col..],
                        left: &left[blk_row..],
                        plane,
                        plane_bsize,
                    };
                    let r = encode_block_coeffs_full(
                        txb_residuals[idx],
                        tx_size,
                        tx_type,
                        kind,
                        qp,
                        &bctx,
                        opt,
                        ttx,
                        allow_update_cdf,
                        enc,
                        cdfs,
                        ext_tx_cdf,
                    );
                    r.txb_entropy_ctx as i8
                };
                above[blk_col..blk_col + txw].fill(cul);
                left[blk_row..blk_row + txh].fill(cul);
                idx += 1;
                blk_col += txw;
            }
            blk_row += txh;
        }
        BlockContexts { above, left }
    }

    /// The pixel-domain reconstruction distortion for a transform block — the SSE
    /// the encoder's final RD uses. Reconstructs `pred + inv_txfm(dqcoeff)` (clamped
    /// to the bd pixel range, via `av1_inv_txfm2d_add`) and returns the sum of
    /// squared differences vs `source`. `dqcoeff` has `inv_input_len(tx_size)`
    /// entries; `pred`/`source`/output are the full `TX_W x TX_H` pixel block
    /// (contiguous, stride = TX_W). Pixels are u16 (libaom's internal representation
    /// for all bit depths; for bd=8 the values are simply <= 255).
    pub fn pixel_distortion(
        dqcoeff: &[i32],
        tx_size: usize,
        tx_type: usize,
        pred: &[u16],
        source: &[u16],
        bd: i32,
    ) -> i64 {
        let w = TX_W[tx_size];
        let h = TX_H[tx_size];
        let mut recon = pred[..w * h].to_vec();
        aom_dsp::transform::inv_txfm2d::av1_inv_txfm2d_add(
            dqcoeff, &mut recon, w, tx_type, tx_size, bd,
        );
        aom_dsp::dist::highbd_sse(&recon, w, source, w, w, h)
    }

    /// `RIGHT_SIGNED_SHIFT(value, n)` (`aom_ports/mem.h`): arithmetic right shift for
    /// `n >= 0`, or a left shift by `-n` for `n < 0`.
    #[inline]
    fn right_signed_shift_i64(value: i64, n: i32) -> i64 {
        if n < 0 { value << (-n) } else { value >> n }
    }

    /// `dist_block_tx_domain` non-QM path (av1/encoder/tx_search.c) — the
    /// transform-domain distortion (`dist`) and coefficient energy (`sse`) for one
    /// transform block, normalized to the common Q4 scale. This is the distortion
    /// term the per-txb intra RD cost feeds to [`rd::rdcost`], computed without an
    /// inverse transform (unlike [`pixel_distortion`]).
    ///
    /// Composes the validated [`aom_dsp::dist::block_error`] /
    /// [`aom_dsp::dist::highbd_block_error`] with the exact per-tx-size normalization
    /// shift `(MAX_TX_SCALE - av1_get_tx_scale(tx_size)) * 2` (with `MAX_TX_SCALE ==
    /// 1`); the shift is **negative** — a left shift — for 64-wide transforms
    /// (`tx_scale == 2`). `coeff` / `dqcoeff` must each hold at least
    /// `av1_get_max_eob(tx_size) = txb_wide * txb_high` entries; only that prefix is
    /// read (matching C's `buffer_length`). Returns `(dist, sse)`.
    #[inline(always)]
    pub fn dist_block_tx_domain(
        coeff: &[i32],
        dqcoeff: &[i32],
        tx_size: usize,
        bd: u8,
    ) -> (i64, i64) {
        let n = txb_wide(tx_size) * txb_high(tx_size);
        let (dist, sse) = if bd > 8 {
            aom_dsp::dist::highbd_block_error(&coeff[..n], &dqcoeff[..n], bd)
        } else {
            aom_dsp::dist::block_error(&coeff[..n], &dqcoeff[..n])
        };
        // shift = (MAX_TX_SCALE - av1_get_tx_scale(tx_size)) * 2, MAX_TX_SCALE = 1.
        let shift = (1 - tx_scale(tx_size)) * 2;
        (
            right_signed_shift_i64(dist, shift),
            right_signed_shift_i64(sse, shift),
        )
    }

    /// `dist_block_tx_domain` (av1/encoder/tx_search.c:1131) with the QM-PSNR
    /// distortion-metric arm: when a per-transform forward matrix resolves AND the
    /// QM-PSNR metric is active, the block error is QM-weighted
    /// ([`aom_dsp::dist::block_error_qm`], scan-indexed — C passes `xd->bd` for highbd
    /// and a literal 8 for lowbd, which `bd` covers directly); otherwise this is
    /// exactly [`dist_block_tx_domain`] (C's `qmatrix == NULL ||
    /// !use_qm_dist_metric` fallthrough at :1150/:1159). Same
    /// `(MAX_TX_SCALE - tx_scale) * 2` normalization on both arms.
    pub fn dist_block_tx_domain_qm(
        coeff: &[i32],
        dqcoeff: &[i32],
        tx_size: usize,
        bd: u8,
        qmatrix: Option<&[u8]>,
        scan: &[i16],
        use_qm_dist_metric: bool,
    ) -> (i64, i64) {
        let qm = match qmatrix {
            Some(qm) if use_qm_dist_metric => qm,
            _ => return dist_block_tx_domain(coeff, dqcoeff, tx_size, bd),
        };
        let n = txb_wide(tx_size) * txb_high(tx_size);
        let (dist, sse) =
            aom_dsp::dist::block_error_qm(&coeff[..n], &dqcoeff[..n], qm, &scan[..n], bd);
        let shift = (1 - tx_scale(tx_size)) * 2;
        (
            right_signed_shift_i64(dist, shift),
            right_signed_shift_i64(sse, shift),
        )
    }

    /// Resolve the per-transform FORWARD QM slice for the tx-search distortion —
    /// the `quant_param.qmatrix` C threads from `av1_setup_qmatrix` into
    /// `dist_block_tx_domain` (tx_search.c:2204-2249): `Some` only when the
    /// [`QuantParams`] carries a frame QM context resolving a genuine matrix for
    /// `(tx_size, tx_type)` (2-D transforms below the flat level).
    pub fn dist_qmatrix<'a>(
        qp: &QuantParams<'a>,
        tx_size: usize,
        tx_type: usize,
    ) -> Option<&'a [u8]> {
        resolve_qm(qp, tx_size, tx_type).0
    }

    /// Coefficient-level per-transform-block RD cost — the core of the speed-0 intra
    /// tx-type RD evaluation (av1/encoder/tx_search.c): given the outputs of
    /// [`xform_quant_optimize`] (`coeff` = forward-transform coefficients,
    /// `qcoeff` = quantized, `dqcoeff` = dequantized, plus `eob` and the entropy
    /// contexts), compute
    /// `RDCOST(rdmult, cost_coeffs_txb(qcoeff, …), dist_block_tx_domain(coeff, dqcoeff, …))`.
    ///
    /// The rate here is the coefficient-coding bits only ([`aom_dsp::txb::cost_coeffs_txb`]);
    /// the block-level mode / tx-type signaling bits are added by the caller and are
    /// out of scope for this txb-level primitive. Distortion is transform-domain
    /// ([`dist_block_tx_domain`]). `cost_tables` are the derived
    /// `LV_MAP_COEFF_COST` / `LV_MAP_EOB_COST` cost tables; `rdmult` is the RD
    /// multiplier from [`rd::av1_compute_rd_mult_based_on_qindex`].
    #[allow(clippy::too_many_arguments)]
    pub fn txb_rd_cost(
        coeff: &[i32],
        qcoeff: &[i32],
        dqcoeff: &[i32],
        eob: usize,
        tx_size: usize,
        tx_type: usize,
        txb_skip_ctx: usize,
        dc_sign_ctx: usize,
        cost_tables: &CoeffCostTables,
        rdmult: i32,
        bd: u8,
    ) -> i64 {
        let rate = aom_dsp::txb::cost_coeffs_txb(
            qcoeff,
            eob,
            tx_size,
            tx_type,
            txb_skip_ctx,
            dc_sign_ctx,
            cost_tables,
        );
        let (dist, _sse) = dist_block_tx_domain(coeff, dqcoeff, tx_size, bd);
        rd::rdcost(rdmult, rate, dist)
    }

    /// `read_coding_block_plane` — decode inverse of [`encode_coding_block_plane`]: iterate a
    /// plane's transform blocks in raster order, reading each txb's coefficients via
    /// `read_coeffs_txb_full` with the `get_txb_ctx`-derived contexts, threading the above/left
    /// entropy context (`txb_entropy_context` cul level) exactly as the encoder does. Returns
    /// the per-txb decoded coefficients (raster order) + the final [`BlockContexts`].
    /// `tx_type_chroma` is the luma-derived tx_type used for chroma planes (ignored for luma,
    /// which reads its own).
    #[allow(clippy::too_many_arguments)]
    pub fn read_coding_block_plane(
        dec: &mut OdEcDec,
        cdfs: &mut [u16],
        ext_tx_cdf: &mut [u16],
        plane_bsize: usize,
        tx_size: usize,
        tx_type_chroma: usize,
        plane: usize,
        allow_update_cdf: bool,
        ttx: &TxTypeContext,
    ) -> (Vec<Vec<i32>>, BlockContexts) {
        let uw = BLK_W[plane_bsize] >> 2;
        let uh = BLK_H[plane_bsize] >> 2;
        let txw = TXU_W[tx_size];
        let txh = TXU_H[tx_size];
        assert!(
            uw.is_multiple_of(txw) && uh.is_multiple_of(txh),
            "tx_size must tile plane_bsize evenly"
        );
        let area = aom_dsp::txb::txb_wide(tx_size) * aom_dsp::txb::txb_high(tx_size);
        let mut above = vec![0i8; uw];
        let mut left = vec![0i8; uh];
        let mut coeffs = Vec::new();
        let mut blk_row = 0;
        while blk_row < uh {
            let mut blk_col = 0;
            while blk_col < uw {
                let (txb_skip_ctx, dc_sign_ctx) = aom_dsp::txb::get_txb_ctx(
                    plane_bsize,
                    tx_size,
                    plane,
                    &above[blk_col..],
                    &left[blk_row..],
                );
                let mut tcoeff = vec![0i32; area];
                let (eob, tx_type) = aom_dsp::txb::read_coeffs_txb_full(
                    dec,
                    cdfs,
                    ext_tx_cdf,
                    &mut tcoeff,
                    tx_size,
                    plane,
                    txb_skip_ctx as usize,
                    dc_sign_ctx as usize,
                    allow_update_cdf,
                    ttx.is_inter,
                    ttx.reduced,
                    ttx.signal_gate,
                    tx_type_chroma,
                );
                let cul = aom_dsp::txb::txb_entropy_context(&tcoeff, tx_size, tx_type, eob) as i8;
                above[blk_col..blk_col + txw].fill(cul);
                left[blk_row..blk_row + txh].fill(cul);
                coeffs.push(tcoeff);
                blk_col += txw;
            }
            blk_row += txh;
        }
        (coeffs, BlockContexts { above, left })
    }
} // mod root_internals

/// Residual reconstruction (dequant + inverse transform + add) — moved to the
/// shared [`aom_dsp::recon`] crate and re-exported here. See
/// [`aom_dsp::recon::reconstruct_txb`].
#[cfg(feature = "__internals")]
pub use aom_dsp::recon::reconstruct_txb;
#[cfg(not(feature = "__internals"))]
#[allow(unused_imports)]
pub(crate) use aom_dsp::recon::reconstruct_txb;
