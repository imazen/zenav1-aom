//! `av1_encode_intra_block_plane` (av1/encoder/encodemb.c:801) — the winner
//! re-encode pass.
//!
//! After the RD searches pick a block's winner modes / tx layout, the encoder
//! re-encodes the block for real: a per-txb `av1_foreach_transformed_block_in_plane`
//! walk running `encode_block_intra` + `av1_set_txb_context`
//! (`encode_block_intra_and_set_context`, encodemb.c:788). Per txb:
//!
//! 1. `av1_predict_intra_block_facade` — predict INTO the recon plane.
//! 2. skip arm (`xd->mi[0]->skip_txfm`): `eob = 0`, `txb_entropy_ctx = 0`, no
//!    transform (encodemb.c:722-724). In the KEY-frame intra RD path this arm
//!    is dead: `pick_sb_modes` zeroes `mbmi->skip_txfm` (partition_search.c:910)
//!    and nothing in the intra RD path sets it (the `mbmi->skip_txfm = 1`
//!    writers live in `av1_txfm_search`, inter-only — tx_search.c:3878).
//! 3. else: `av1_subtract_txb` -> `tx_type = av1_get_tx_type(Y)` (the
//!    tx_type_map read, [`get_tx_type_y`]) -> `av1_xform_quant` with
//!    `quant_idx = use_trellis ? AV1_XFORM_QUANT_FP : AV1_XFORM_QUANT_B`
//!    (`USE_B_QUANT_NO_TRELLIS == 1`, encodemb.c:737-741) -> when trellis:
//!    `get_txb_ctx` + `av1_optimize_b` (rate discarded — `dummy_rate_cost`).
//! 4. `if (*eob) av1_inverse_transform_block` — reconstruct into the recon
//!    plane (encodemb.c:759-763).
//! 5. `if (*eob == 0 && plane == 0) update_txk_array(.., DCT_DCT)` — the
//!    tx_type_map reset (encodemb.c:770-779), [`update_txk_array`].
//! 6. `if (plane == AOM_PLANE_Y && xd->cfl.store_y) cfl_store_tx(..)` — load
//!    the CfL context from the just-reconstructed luma (encodemb.c:781-785).
//! 7. `av1_set_txb_context` — stamp `txb_entropy_ctx` over the txb's
//!    above/left units (encodemb.h:141-147; full-footprint memset, NOT the
//!    frame-clipped `av1_set_entropy_contexts`).
//!
//! ## Final-encode trellis gating (verified against the default encoder config)
//!
//! `enable_optimize_b` at every intra call site is
//! `cpi->optimize_seg_arr[segment_id]` (intra_mode_search.c:899,
//! partition_search.c:422, tx_search.c:2101), which encodeframe.c:2266-2273
//! sets to `NO_TRELLIS_OPT` for lossless segments and to
//! `sf.rd_sf.optimize_coefficients` otherwise. With the default
//! `--disable-trellis-quant=0`, `init_rd_sf` (speed_features.c:2488-2493)
//! yields `FULL_TRELLIS_OPT` for non-lossless. `is_trellis_used`
//! (encodemb.h:153-159) then returns true regardless of `dry_run` (only
//! `FINAL_PASS_TRELLIS_OPT` checks `dry_run != OUTPUT_ENABLED`), so the
//! speed-0 final encode is ALWAYS `AV1_XFORM_QUANT_FP` + `av1_optimize_b`.
//! `av1_optimize_b` itself (encodemb.c:87-103) short-circuits to
//! `av1_cost_skip_txb` when `eob == 0 || !optimize_seg_arr[seg] ||
//! lossless[seg]`; the two non-eob outs are unreachable whenever
//! `use_trellis` is true (lossless forces `NO_TRELLIS_OPT` upstream), which
//! is exactly [`crate::xform_quant_optimize`]'s model. `av1_dropout_qcoeff`
//! has ZERO call sites in libaom v3.14.1 (definition only) — dropout is NOT
//! part of any encode path.
//!
//! ## Scope
//!
//! All 3 plane arms: [`encode_intra_block_plane_y`] (luma) and
//! [`encode_intra_block_plane_uv`] (each chroma plane; the `plane &&
//! !xd->is_chroma_ref` early return is the CALLER's gate — encodemb.c:806).
//! The chroma arm differs from luma per the C body exactly by: prediction
//! from `get_uv_mode(mbmi->uv_mode)` incl. the signalled-CfL path
//! (`av1_predict_intra_block_facade`'s `uv_mode == UV_CFL_PRED` arm predicts
//! DC then applies the WINNER's `cfl_alpha_idx`/`cfl_alpha_signs` AC; the
//! DC-prediction cache is INACTIVE outside `cfl_rd_pick_alpha`, so the
//! fresh-DC path runs every txb); `av1_get_tx_type`'s PLANE_TYPE_UV arm
//! ([`crate::tx_search::uv_intra_tx_type`]); the chroma trellis rd
//! multiplier (`plane_rd_mult[0][PLANE_TYPE_UV] = 13`); NO
//! `update_txk_array` reset (`plane == 0` gate, encodemb.c:770) and NO
//! `cfl_store_tx` (`plane == AOM_PLANE_Y` gate, encodemb.c:782).
//!
//! MISSING: frame-edge clipped walks (`max_block_wide/high` —
//! interior blocks only, same scope as the luma/chroma RD walks); block sizes
//! above 64x64 (the `mu_blocks` outer walk of
//! `av1_foreach_transformed_block_in_plane` degenerates to a plain raster for
//! `bsize <= 64x64`, encodemb.c:560-582 — sb128 out of the current envelope).
//!
//! The `tx_type_map` here is the RDO-time BLOCK-LOCAL buffer
//! (`xd->tx_type_map = txfm_info->tx_type_map_`, stride
//! `mi_size_wide[bsize]` — partition_search.c:895-896). Only txb-origin cells
//! are ever read on the KEY-frame path (`av1_get_tx_type` Y reads the origin;
//! intra UV never reads the luma map); non-origin cells are dead state.

use crate::intra_uv_rd::{CflDcCache, CflPredict, UV_CFL_PRED, UvRdEnv, predict_uv_txb};
use crate::tx_search::{
    BLK_H_B, BLK_W_B, MI_SIZE_HIGH_B, MI_SIZE_WIDE_B, TXS_H, TXS_W, TXSIZE_SQR_UP_MAP,
    max_block_units, trellis_rdmult_intra, trellis_rdmult_intra_y, uv_intra_tx_type,
};
use crate::{BlockContext, OptimizeInputs, QuantKind, QuantParams};
use aom_dsp::dist::highbd_subtract_block;
use aom_dsp::entropy::partition::{get_plane_block_size, intra_avail};
use aom_dsp::intra::cfl::{CflCtx, cfl_store_tx};
use aom_dsp::intra::predict_intra_high_in_place;
use aom_dsp::transform::inv_txfm2d::av1_inverse_transform_add_into;
use aom_dsp::txb::{CoeffCostTables, get_txb_ctx, txb_high, txb_wide};

/// `TRELLIS_OPT_TYPE` (encodemb.h:43-48). C-valued discriminants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::enum_variant_names)]
pub enum TrellisOptType {
    /// `NO_TRELLIS_OPT` — no trellis optimization.
    NoTrellisOpt = 0,
    /// `FULL_TRELLIS_OPT` — trellis in all stages (speed-0 default,
    /// `--disable-trellis-quant=0` non-lossless).
    FullTrellisOpt = 1,
    /// `FINAL_PASS_TRELLIS_OPT` — trellis only in the final encode pass.
    FinalPassTrellisOpt = 2,
    /// `NO_ESTIMATE_YRD_TRELLIS_OPT` — trellis except in `estimate_yrd_for_sb`.
    NoEstimateYrdTrellisOpt = 3,
}

/// `is_trellis_used` (encodemb.h:153-159). `dry_run_output_enabled` is
/// `dry_run == OUTPUT_ENABLED` (tokenize.h: `OUTPUT_ENABLED = 0`,
/// `DRY_RUN_NORMAL = 1`; the sbuv-preamble re-encode passes `DRY_RUN_NORMAL`).
pub fn is_trellis_used(optimize_b: TrellisOptType, dry_run_output_enabled: bool) -> bool {
    if optimize_b == TrellisOptType::NoTrellisOpt {
        return false;
    }
    if optimize_b == TrellisOptType::FinalPassTrellisOpt && !dry_run_output_enabled {
        return false;
    }
    true
}

/// `av1_get_tx_type` (blockd.h:1283) — the `PLANE_TYPE_Y` arm: lossless or
/// `txsize_sqr_up_map[tx_size] > TX_32X32` returns `DCT_DCT`; otherwise the
/// block-local tx_type_map cell at `(blk_row, blk_col)`. The Y arm has NO
/// demote-to-DCT check (unlike UV) — the map invariantly holds in-set types
/// (C asserts `av1_ext_tx_used[set][type]`, live in the shim build).
pub fn get_tx_type_y(
    lossless: bool,
    tx_size: usize,
    tx_type_map: &[u8],
    map_stride: usize,
    blk_row: usize,
    blk_col: usize,
) -> usize {
    const TX_32X32: usize = 3;
    if lossless || TXSIZE_SQR_UP_MAP[tx_size] > TX_32X32 {
        return 0; // DCT_DCT
    }
    tx_type_map[blk_row * map_stride + blk_col] as usize
}

/// `update_txk_array` (blockd.h:1260-1281): stamp `tx_type` at the txb origin
/// cell, plus — for 64-wide/-high tx sizes — every 16x16 unit inside the txb
/// (the chroma-max-32x32 constraint workaround the C comments describe).
pub fn update_txk_array(
    tx_type_map: &mut [u8],
    map_stride: usize,
    blk_row: usize,
    blk_col: usize,
    tx_size: usize,
    tx_type: usize,
) {
    tx_type_map[blk_row * map_stride + blk_col] = tx_type as u8;
    let txw = TXS_W[tx_size] >> 2;
    let txh = TXS_H[tx_size] >> 2;
    // tx_size_wide_unit[TX_64X64] == 16; tx_size_wide_unit[TX_16X16] == 4.
    if txw == 16 || txh == 16 {
        let tx_unit = 4usize;
        let mut idy = 0;
        while idy < txh {
            let mut idx = 0;
            while idx < txw {
                tx_type_map[(blk_row + idy) * map_stride + blk_col + idx] = tx_type as u8;
                idx += tx_unit;
            }
            idy += tx_unit;
        }
    }
}

/// The MACROBLOCK(D) state `av1_encode_intra_block_plane` reads for the LUMA
/// plane, as plain data (the [`crate::tx_search::TxfmYrdEnv`] convention).
pub struct EncodeIntraYEnv<'a> {
    /// Actual frame edges when the encoder pads transform residuals.
    pub frame_edge: Option<crate::border_pad::FrameEdge>,
    // intra_avail frame geometry (aom_dsp::entropy::partition::intra_avail).
    pub sb_size: usize,
    /// `mbmi->bsize` (luma block size; also the plane_bsize for plane 0).
    pub bsize: usize,
    pub mi_row: i32,
    pub mi_col: i32,
    pub up_available: bool,
    pub left_available: bool,
    pub tile_col_end: i32,
    pub tile_row_end: i32,
    pub partition: usize,
    pub mi_cols: i32,
    pub mi_rows: i32,
    // Pixel planes: `recon[ref_off]` = block top-left in the reconstruction
    // plane (prediction reads + reconstruction writes); `src[src_off]` in the
    // source plane.
    pub ref_off: usize,
    pub ref_stride: usize,
    pub src: &'a [u16],
    pub src_off: usize,
    pub src_stride: usize,
    // Prediction config.
    pub disable_edge_filter: bool,
    pub filter_type: i32,
    // Winner mode info (the mbmi fields the walk reads).
    pub mode: usize,
    /// Unscaled angle delta (x3 `ANGLE_STEP` applied internally).
    pub angle_delta: i32,
    pub use_filter_intra: bool,
    pub filter_intra_mode: usize,
    /// `av1_get_tx_size(AOM_PLANE_Y, xd)` = `mbmi->tx_size` (the uniform
    /// winner size; lossless forces TX_4X4 upstream).
    pub tx_size: usize,
    /// `xd->mi[0]->skip_txfm` (0 throughout the KEY-frame intra RD path).
    pub skip_txfm: bool,
    pub lossless: bool,
    pub reduced_tx_set_used: bool,
    pub bd: u8,
    // Quantizer + trellis.
    pub rows: &'a aom_dsp::quant::PlaneQuantRows<'a>,
    /// `x->rdmult` (the trellis rdmult derives via [`trellis_rdmult_intra_y`]).
    pub rdmult: i32,
    /// `cpi->oxcf.algo_cfg.sharpness` (0 default).
    pub sharpness: i32,
    /// Coefficient cost tables at the block's (txs_ctx, PLANE_TYPE_Y) — the
    /// trellis' rate inputs (the walk discards the returned rate, C's
    /// `dummy_rate_cost`).
    pub coeff_costs: &'a CoeffCostTables<'a>,
    /// `cpi->optimize_seg_arr[mbmi->segment_id]`.
    pub enable_optimize_b: TrellisOptType,
    /// `dry_run == OUTPUT_ENABLED` (the sbuv preamble passes DRY_RUN_NORMAL
    /// => false).
    pub dry_run_output_enabled: bool,
    /// The block's above/left entropy contexts (read only when
    /// `enable_optimize_b != NO_TRELLIS_OPT`, encodemb.c:817-819).
    pub above_ctx: &'a [i8],
    pub left_ctx: &'a [i8],
    /// Frame QM level for LUMA (`qmatrix_level_y`), `None` = QM off. The
    /// re-encode's `xform_quant_optimize`/`xform_quant` resolve the
    /// per-(tx_size, tx_type) matrices internally (`av1_setup_qmatrix`).
    pub qm_level: Option<usize>,
    /// Palette-Y state (`mbmi->palette_mode_info` Y half + colour-index map):
    /// when `Some`, per-txb prediction is the map fill
    /// (`av1_predict_intra_block`'s `use_palette` arm) instead of spatial
    /// intra prediction — everything downstream (subtract/tx/quant/recon) is
    /// unchanged.
    pub palette: Option<crate::tx_search::PaletteYrd<'a>>,
    /// `oxcf.tune_cfg` knobs ([`crate::TuneKnobs`]): the QM-PSNR trellis
    /// distortion metric + the IQ/SSIMULACRA2 trellis rshift.
    pub tune: crate::TuneKnobs,
}

/// One re-encoded txb's outputs (the `p->qcoeff/dqcoeff/eobs/txb_entropy_ctx`
/// slots plus the tx_type actually used).
/// A txb's quantized and dequantized coefficients in ONE buffer:
/// `qcoeff = coeffs[..n]`, `dqcoeff = coeffs[n..2n]` — the two arrays always
/// have the same length `n = txb_wide*txb_high` (both empty on the skip arm,
/// where C leaves the shared scratch untouched). Inline for `n ≤ 32`, which
/// the s3 census says is **57.2 % of forward transforms** (4x4 at 40.5 % plus
/// 4x8/8x4 at 16.7 %); a spilled txb pays ONE heap allocation instead of the
/// split-field form's two (~50k → ~25k per 1 MP encode, and `Clone` becomes
/// a single memcpy).
///
/// KB-PERF-49: the coefficient data was `Vec<i32>` MOVED out of the
/// transform/quantize scratch with `core::mem::take`, which emptied the scratch
/// on every txb and made its buffers regrow from zero — **4,822,422 of
/// 7,378,761 allocations (62 %) were that regrowth**. Copying into an inline
/// buffer instead lets the pooled scratch (KB-PERF-48) keep its allocation for
/// the life of the thread, and the copy is free for the 57.2 % that fit inline.
pub(crate) type TxbCoeffPair = smallvec::SmallVec<[i32; 64]>;

/// `qcoeff ‖ dqcoeff` in one `TxbCoeffPair` — `n ≤ 32` fills a fixed buffer
/// via `copy_ctx`'s literal-length arms and wraps it with `from_buf_and_len`
/// (no `memcpy` call); `n > 32` spills once via `with_capacity` + two
/// `extend_from_slice`s.
#[inline]
pub(crate) fn coeff_pair(qcoeff: &[i32], dqcoeff: &[i32]) -> TxbCoeffPair {
    debug_assert_eq!(qcoeff.len(), dqcoeff.len(), "txb coeff pair length");
    let n = qcoeff.len();
    if n <= 32 {
        let mut a = [0i32; 64];
        crate::tx_search::copy_ctx(&mut a[..n], qcoeff, n);
        crate::tx_search::copy_ctx(&mut a[n..2 * n], dqcoeff, n);
        TxbCoeffPair::from_buf_and_len(a, 2 * n)
    } else {
        let mut v = TxbCoeffPair::with_capacity(2 * n);
        v.extend_from_slice(qcoeff);
        v.extend_from_slice(dqcoeff);
        v
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TxbEncode {
    /// The tx type used by the transform (skip arm: DCT_DCT).
    pub tx_type: usize,
    pub eob: u16,
    pub txb_entropy_ctx: u8,
    /// `qcoeff ‖ dqcoeff` — see [`TxbCoeffPair`]. (Both empty on the skip arm.)
    /// `pub(crate)` for the intrabc constructor in `encode_sb`; read via
    /// [`TxbEncode::qcoeff`]/[`TxbEncode::dqcoeff`].
    pub(crate) coeffs: TxbCoeffPair,
    /// `get_txb_ctx`'s `(txb_skip_ctx, dc_sign_ctx)` derived for this txb from
    /// the *pre*-write neighbour contexts (the same pair the trellis used to
    /// select its rate tables, exposed here for the pack-stage coefficient
    /// writer — `av1_write_coeffs_txb`/[`write_coeffs_txb_full`](aom_dsp::txb::write_coeffs_txb_full)
    /// need the identical values the RD search already computed). `0` on the
    /// `skip_txfm` arm (dead in the KEY intra envelope).
    pub txb_skip_ctx: usize,
    pub dc_sign_ctx: usize,
}

impl TxbEncode {
    /// This txb's quantized coefficients — `coeffs[..n]` where `n` is the
    /// txb's coefficient area (`txb_wide * txb_high`); empty on the skip arm.
    #[inline]
    pub fn qcoeff(&self) -> &[i32] {
        &self.coeffs[..self.coeffs.len() / 2]
    }
    /// This txb's dequantized coefficients — `coeffs[n..]`.
    #[inline]
    pub fn dqcoeff(&self) -> &[i32] {
        &self.coeffs[self.coeffs.len() / 2..]
    }
}

/// The walk's outputs: per-txb results in raster order plus the final local
/// entropy-context arrays (C-local `ta`/`tl`, discarded by the C caller —
/// exposed for differential visibility; the tile-level contexts are NOT
/// written by this pass).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodeIntraPlaneOutcome {
    pub txbs: TxbsVec,
    /// First `max_blocks_wide` entries are the walk's final ctx; the tail is
    /// the zero init. Fixed arrays — two `Vec`s per call were ~100k
    /// alloc+memset+memcpy hits per 1 MP encode.
    pub ta: [i8; 32],
    pub tl: [i8; 32],
}

thread_local! {
    /// KB-PERF-48: per-thread reusable transform/quantize scratch for the two
    /// plane encode walks. Each walk used to build its own
    /// `XformQuantScratch::default()`, so its three buffers grew from empty on
    /// EVERY leaf — **412,208 allocations per 1 MP encode**.
    ///
    /// **This is MERGED on a policy, not on a Linux win**, and the record is
    /// `benchmarks/encoder_tlspool_windows_2026-09-10.md`: it measures
    /// **+0.23 % on Linux/glibc** and **−0.600 % on `windows-11-arm`** (24/24
    /// rounds, p<0.0001) — the same byte-identical code, sign reversed, because
    /// on glibc the `malloc`/`free` pairs it removes are close to a free-list
    /// pop while Microsoft's heap charges far more per call.
    ///
    /// The standing instruction is to **take allocation reductions that cost
    /// under a percent**: they compound, and locality only improves once the
    /// churn is broadly gone. A per-change reject-on-any-regression rule is the
    /// wrong stopping rule for this class — it would have rejected every step of
    /// a compounding sequence on the platform that understates it.
    ///
    /// A pool rather than a threaded parameter because `encode_b_intra_dry` has
    /// 28 call sites through a recursive walk; the two plane functions have five
    /// between them and neither has an early return, so taking the scratch at
    /// entry and putting it back at exit is total.
    ///
    /// Byte-inert by construction: `XformQuantScratch`'s buffers are refilled
    /// with `clear()` + `resize(_, 0)` before every use (KB-PERF-2), so a
    /// carried-over allocation holds exactly what a fresh one would.
    static XQ_POOL_Y: core::cell::RefCell<crate::XformQuantScratch> =
        core::cell::RefCell::new(crate::XformQuantScratch::default());
    static XQ_POOL_UV: core::cell::RefCell<crate::XformQuantScratch> =
        core::cell::RefCell::new(crate::XformQuantScratch::default());
    /// Per-call `residual` scratch — `highbd_subtract_block` writes every
    /// element before any read (the live prefix is sliced to `txw*txh`), so a
    /// carried-over buffer needs no re-zero; grow-only keeps capacity across
    /// alternating tx sizes. One pool per plane mirrors `XQ_POOL_*` (the two
    /// walks never nest).
    static RESIDUAL_POOL_Y: core::cell::RefCell<Vec<i16>> =
        const { core::cell::RefCell::new(Vec::new()) };
    static RESIDUAL_POOL_UV: core::cell::RefCell<Vec<i16>> =
        const { core::cell::RefCell::new(Vec::new()) };
    /// Backing storage of dropped `TxbsVec`s. A losing partition candidate's
    /// `EncodeIntraPlaneOutcome`s die by the ten-thousand per encode and each
    /// carried an exact-capacity `Vec` — pooling the buffer turns the
    /// alloc/free pair into a pop/push. Bounded (threads × 32 vecs × a leaf's
    /// txb count) and per-thread, so zero contention under tile threading.
    static TXBS_POOL: core::cell::RefCell<Vec<Vec<TxbEncode>>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

/// A `Vec<TxbEncode>` whose allocation returns to [`TXBS_POOL`] on drop.
/// Derefs to `Vec`, so `out.txbs[k]` / `&out.txbs` / `.len()` all read the
/// same; `Clone` draws a pooled buffer rather than a fresh allocation.
pub struct TxbsVec(Vec<TxbEncode>);

impl TxbsVec {
    /// Pool-pop or fresh — the pooled Vec is `clear()`ed, so contents are
    /// identical to `Vec::new()` either way.
    pub fn new() -> Self {
        Self(TXBS_POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default())
    }
    /// `Vec::with_capacity` — a pooled Vec keeps its capacity (`reserve` only
    /// grows it), so the exact-fit walk alloc happens at most once per size.
    pub fn with_capacity(n: usize) -> Self {
        let mut v = Self::new();
        v.0.reserve(n);
        v
    }
}

impl Default for TxbsVec {
    fn default() -> Self {
        Self::new()
    }
}

impl core::ops::Deref for TxbsVec {
    type Target = Vec<TxbEncode>;
    fn deref(&self) -> &Vec<TxbEncode> {
        &self.0
    }
}
impl core::ops::DerefMut for TxbsVec {
    fn deref_mut(&mut self) -> &mut Vec<TxbEncode> {
        &mut self.0
    }
}
impl Drop for TxbsVec {
    fn drop(&mut self) {
        let mut v = core::mem::take(&mut self.0);
        if v.capacity() > 0 {
            v.clear();
            TXBS_POOL.with(|p| {
                let mut p = p.borrow_mut();
                if p.len() < 32 {
                    p.push(v);
                }
            });
        }
    }
}
impl Clone for TxbsVec {
    fn clone(&self) -> Self {
        let mut v = Self::new();
        v.0.clone_from(&self.0);
        v
    }
}
impl PartialEq for TxbsVec {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for TxbsVec {}
impl core::fmt::Debug for TxbsVec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.0.fmt(f)
    }
}

/// `av1_encode_intra_block_plane(cpi, x, bsize, AOM_PLANE_Y, dry_run,
/// enable_optimize_b)` (encodemb.c:801-823) — see the module docs for the
/// per-txb sequence and gating. `recon` is predicted into and reconstructed
/// in place; `tx_type_map` (stride `mi_size_wide[bsize]`) is read per txb and
/// reset to DCT_DCT at `eob == 0`; `cfl` = `Some` models `xd->cfl.store_y`
/// (the sbuv preamble sets it via `store_cfl_required_rdo`,
/// intra_mode_search.c:890) and receives every txb's reconstructed luma.
pub fn encode_intra_block_plane_y(
    env: &EncodeIntraYEnv,
    recon: &mut [u16],
    tx_type_map: &mut [u8],
    mut cfl: Option<&mut CflCtx>,
) -> EncodeIntraPlaneOutcome {
    let bsize = env.bsize;
    let (bw, bh) = (BLK_W_B[bsize], BLK_H_B[bsize]);
    let tx_size = env.tx_size;
    let (txw, txh) = (TXS_W[tx_size], TXS_H[tx_size]);
    let (txw_unit, txh_unit) = (txw >> 2, txh >> 2);
    let max_blocks_wide = MI_SIZE_WIDE_B[bsize];
    let max_blocks_high = MI_SIZE_HIGH_B[bsize];
    let map_stride = max_blocks_wide;
    // C clips the tx-block LOOP to the visible frame area (`max_block_wide`/
    // `max_block_high`, av1_common_int.h:1568): a partial edge block's off-frame
    // tx sub-blocks are never predicted/coded (the predictor asserts
    // `n_top_px >= 0`). Luma plane, so no subsampling. The map stride and
    // neighbour-context arrays stay the FULL block width.
    let blocks_wide_visible = max_blocks_wide.min((env.mi_cols - env.mi_col).max(0) as usize);
    let blocks_high_visible = max_blocks_high.min((env.mi_rows - env.mi_row).max(0) as usize);

    // ta/tl are the running per-txb entropy context (init from the block's real
    // above/left neighbour context, then stamped per-txb below). They feed BOTH
    // the trellis (`av1_optimize_b`, when enabled) AND the `get_txb_ctx` that
    // derives the WRITTEN `txb_skip_ctx`/`dc_sign_ctx` (the non-optimize arm
    // below). C keeps these separate: the trellis fills its own `ta/tl` only when
    // `enable_optimize_b` (encodemb.c:817-819), but the write path ALWAYS derives
    // its ctx from the real `pd->above/left_entropy_context` (encodetxb.c:596-598,
    // and the search coeff cost via `av1_cost_coeffs_txb` does the same) — never
    // gated on the trellis. Because the port shares one array for both uses, it
    // must ALWAYS seed from the real neighbour context; gating this on the trellis
    // (as an earlier version did) zeroed the cross-block context for coded-lossless
    // (trellis-off), so a block with a coded left neighbour (e.g. the right half of
    // a VERT split) got txb_skip_ctx=1/dc_sign_ctx=0 instead of the real 3/1 and
    // the coded bytes desynced the decoder. Within-block propagation was already
    // fine; only this first-txb cross-block seed was wrong.
    debug_assert!(max_blocks_wide <= 32 && max_blocks_high <= 32);
    let mut ta = [0i8; 32];
    let mut tl = [0i8; 32];
    crate::tx_search::copy_ctx(&mut ta, env.above_ctx, max_blocks_wide);
    crate::tx_search::copy_ctx(&mut tl, env.left_ctx, max_blocks_high);
    let use_trellis = is_trellis_used(env.enable_optimize_b, env.dry_run_output_enabled);

    // Per-txb working buffers hoisted out of the walk (see
    // `tx_search::TxWalkScratch`): each of these was a fresh `vec![]` per
    // transform block, and `encode_intra_block_plane_y`/`_uv` were the 8th and
    // 9th largest allocator/memset callers in the 2026-08-02 encoder
    // re-profile. Refilled with `clear()` + `resize(_, 0)`, i.e. identical
    // contents. `xq` additionally reuses the forward transform's own buffers;
    // its `qcoeff`/`dqcoeff` are MOVED into `TxbEncode` (they are retained
    // per-txb output, not churn), so those two still allocate as before.
    let mut residual: Vec<i16> = RESIDUAL_POOL_Y.with(|c| core::mem::take(&mut *c.borrow_mut()));
    let mut xq = XQ_POOL_Y.with(|c| core::mem::take(&mut *c.borrow_mut()));
    // The walk appends exactly ceil(w/txw) * ceil(h/txh) txbs — reserve once
    // instead of paying the log-growth realloc chain per leaf. `TxbsVec`
    // pools the backing store across the many dropped leaf candidates.
    let mut txbs = TxbsVec::with_capacity(
        blocks_wide_visible.div_ceil(txw_unit) * blocks_high_visible.div_ceil(txh_unit),
    );
    // `av1_foreach_transformed_block_in_plane` mu-64 chunk walk (encodemb.c:
    // 560-582): a coding block > 64x64 is split into 64x64 units so prediction
    // + reconstruction happen in the SAME chunk order the decoder uses. Above
    // 64x64 the per-txb neighbour pixels AND the has_top_right/has_bottom_left
    // availability are chunk-order-dependent (a txb's top-right may live in a
    // 64-chunk that is coded LATER), so a plain raster walk would read
    // different pixels than C. Luma mu = mi_size_wide[BLOCK_64X64] = 16; for
    // bsize <= 64x64 the outer loop runs once and this is byte-identical to the
    // former plain raster walk.
    let mu_w = MI_SIZE_WIDE_B[12].min(blocks_wide_visible); // BLOCK_64X64
    let mu_h = MI_SIZE_HIGH_B[12].min(blocks_high_visible);
    let mut chunk_r = 0usize;
    while chunk_r < blocks_high_visible {
        let unit_h = (chunk_r + mu_h).min(blocks_high_visible);
        let mut chunk_c = 0usize;
        while chunk_c < blocks_wide_visible {
            let unit_w = (chunk_c + mu_w).min(blocks_wide_visible);
            let mut blk_row = chunk_r;
            while blk_row < unit_h {
                let mut blk_col = chunk_c;
                while blk_col < unit_w {
                    // --- encode_block_intra ---
                    // av1_predict_intra_block_facade: predict INTO the recon plane —
                    // written there directly, as C writes `pd->dst` (the tight scratch
                    // + per-row publish this replaced was a memset plus `txh` memcpy
                    // calls per txb; callgrind put this walk in the port's top memcpy
                    // callers).
                    let txb_off = env.ref_off + (blk_row * env.ref_stride + blk_col) * 4;
                    if let Some(pal) = &env.palette {
                        // av1_predict_intra_block's use_palette arm: the colour-index
                        // map fill at this txb's pixel offset — no spatial prediction.
                        let (x, y) = (blk_col * 4, blk_row * 4);
                        for r in 0..txh {
                            for c in 0..txw {
                                recon[txb_off + r * env.ref_stride + c] =
                                    pal.colors[pal.map[(r + y) * pal.map_stride + c + x] as usize];
                            }
                        }
                    } else {
                        let (n_top, n_topright, n_left, n_bottomleft) = intra_avail(
                            env.sb_size,
                            bsize,
                            env.mi_row,
                            env.mi_col,
                            env.up_available,
                            env.left_available,
                            env.tile_col_end,
                            env.tile_row_end,
                            env.partition,
                            tx_size,
                            0,
                            0,
                            blk_row as i32,
                            blk_col as i32,
                            bw as i32,
                            bh as i32,
                            env.mi_cols,
                            env.mi_rows,
                            env.mode,
                            env.angle_delta * 3, // ANGLE_STEP
                            env.use_filter_intra,
                        );
                        // Census plane tag (`aom_dsp::census`, no-op without the feature):
                        // `predict_intra_high` has no `plane` argument and gains none, so the
                        // plane split is annotated where the caller knows it. `plane_total()`
                        // must equal `intra_total_calls()`; the census tool asserts it.
                        aom_dsp::census::note_plane_intra_pred(0, tx_size);
                        predict_intra_high_in_place(
                            recon,
                            txb_off,
                            env.ref_stride,
                            env.mode,
                            env.angle_delta * 3,
                            env.use_filter_intra,
                            env.filter_intra_mode,
                            env.disable_edge_filter,
                            env.filter_type,
                            tx_size,
                            n_top as usize,
                            n_topright,
                            n_left as usize,
                            n_bottomleft,
                            env.bd as i32,
                        );
                    }

                    let mut tx_type = 0usize; // DCT_DCT
                    let (coeffs, eob, ent_ctx, txb_skip_ctx, dc_sign_ctx): (
                        TxbCoeffPair,
                        _,
                        _,
                        _,
                        _,
                    );
                    if env.skip_txfm {
                        // *eob = 0; p->txb_entropy_ctx[block] = 0 (encodemb.c:722-724).
                        coeffs = TxbCoeffPair::new();
                        eob = 0u16;
                        ent_ctx = 0u8;
                        // Dead arm in the KEY intra envelope (skip_txfm asserted 0 by
                        // the caller); no txb_skip symbol is ever coded for it.
                        txb_skip_ctx = 0;
                        dc_sign_ctx = 0;
                    } else {
                        // av1_subtract_txb — the prediction is read out of the plane
                        // at `ref_stride`; `residual` is fully overwritten before any
                        // read, so the Vec is grow-only (`resize` would truncate on a
                        // smaller tx and refill the grown tail on the next bounce)
                        // and the live `txw*txh` is sliced per use — `xform_quant`
                        // asserts len == txw*txh.
                        let src_txb_off = env.src_off + (blk_row * env.src_stride + blk_col) * 4;
                        if residual.len() < txw * txh {
                            residual.resize(txw * txh, 0);
                        }
                        highbd_subtract_block(
                            txh,
                            txw,
                            &mut residual[..txw * txh],
                            txw,
                            &env.src[src_txb_off..],
                            env.src_stride,
                            &recon[txb_off..],
                            env.ref_stride,
                        );

                        tx_type = get_tx_type_y(
                            env.lossless,
                            tx_size,
                            tx_type_map,
                            map_stride,
                            blk_row,
                            blk_col,
                        );

                        if let Some(edge) = env.frame_edge {
                            let (cols, rows) =
                                edge.visible((0, 0), (bw, bh), (blk_col, blk_row), (txw, txh));
                            crate::border_pad::fill_residue_outside_frame(
                                &mut residual,
                                txw,
                                txw,
                                txh,
                                cols,
                                rows,
                                tx_type,
                            );
                        }

                        // quant_idx: use_trellis ? FP : (USE_B_QUANT_NO_TRELLIS ? B : FP).
                        let kind = if use_trellis {
                            QuantKind::Fp
                        } else {
                            QuantKind::B
                        };
                        let mut qp =
                            QuantParams::from_plane_rows(env.rows, kind, env.bd, env.lossless);
                        if let Some(level) = env.qm_level {
                            qp = qp.with_qm(level, 0);
                            if env.tune.use_qm_dist_metric {
                                qp = qp.with_qm_dist_metric();
                            }
                        }
                        if use_trellis {
                            let bctx = BlockContext {
                                above: &ta[blk_col..],
                                left: &tl[blk_row..],
                                plane: 0,
                                plane_bsize: bsize,
                            };
                            let opt = OptimizeInputs {
                                cost: env.coeff_costs,
                                rdmult: trellis_rdmult_intra_y(
                                    env.rdmult,
                                    env.sharpness,
                                    env.bd,
                                    env.tune.iq_tuning,
                                ),
                                sharpness: env.sharpness,
                            };
                            // av1_xform_quant(FP, use_optimize_b) + get_txb_ctx +
                            // av1_optimize_b; the rate is C's dummy_rate_cost.
                            let r = crate::xform_quant_optimize_split_into(
                                &residual[..txw * txh],
                                tx_size,
                                tx_type,
                                kind,
                                &qp,
                                &qp,
                                &bctx,
                                &opt,
                                &mut xq,
                            );
                            // `xq`'s Vecs are grow-only scratch — `coeff_pair` copies
                            // the whole range, so slice to the live `n_coeffs`.
                            let n = txb_wide(tx_size) * txb_high(tx_size);
                            coeffs = coeff_pair(&xq.qcoeff[..n], &xq.dqcoeff[..n]);
                            eob = r.eob;
                            ent_ctx = r.txb_entropy_ctx;
                            txb_skip_ctx = r.txb_skip_ctx;
                            dc_sign_ctx = r.dc_sign_ctx;
                        } else {
                            let r = crate::xform_quant_into(
                                &residual[..txw * txh],
                                tx_size,
                                tx_type,
                                kind,
                                &qp,
                                false,
                                &mut xq,
                            );
                            let n = txb_wide(tx_size) * txb_high(tx_size);
                            coeffs = coeff_pair(&xq.qcoeff[..n], &xq.dqcoeff[..n]);
                            eob = r.eob;
                            ent_ctx = r.txb_entropy_ctx;
                            // get_txb_ctx: xform_quant (non-optimize_b) doesn't derive
                            // this internally (only the trellis needs it for its rate
                            // estimate) — the pack-stage writer needs it regardless.
                            let (sc, dc) =
                                get_txb_ctx(bsize, tx_size, 0, &ta[blk_col..], &tl[blk_row..]);
                            txb_skip_ctx = sc as usize;
                            dc_sign_ctx = dc as usize;
                        }
                    }

                    // `AOM_TX_DBG=<mi_row>,<mi_col>` — final-encode eob trace.
                    if crate::tx_search::tx_dbg_target()
                        .is_some_and(|(r, c)| r == env.mi_row && c == env.mi_col)
                    {
                        let qh = coeffs[..coeffs.len() / 2]
                            .iter()
                            .take(64)
                            .fold(0u64, |h, &v| {
                                h.wrapping_mul(31).wrapping_add((v as i64 + 32768) as u64)
                            });
                        let rh = residual.iter().take(txw * txh).fold(0u64, |h, &v| {
                            h.wrapping_mul(31).wrapping_add((v as i64 + 32768) as u64)
                        });
                        let ch = xq.coeff.iter().take(txw * txh).fold(0u64, |h, &v| {
                            h.wrapping_mul(31).wrapping_add((v as i64 + 32768) as u64)
                        });
                        let k = env.coeff_costs;
                        let kh = [
                            k.txb_skip,
                            k.base_eob,
                            k.base,
                            k.eob_extra,
                            k.dc_sign,
                            k.lps,
                            k.eob,
                        ]
                        .iter()
                        .fold(0u64, |h, s| {
                            s.iter()
                                .fold(h, |h, &v| h.wrapping_mul(31).wrapping_add(v as i64 as u64))
                        });
                        aom_dsp::trace_out!(
                            "[peob] mi({},{}) blk({},{}) bsize={} tx_size={} tx_type={} skip_txfm={} use_trellis={} eob={} pal={} qm={:?} dq=({},{}) sc={} dc={} ta={:?} tl={:?} rdm={} sh={} iq={:?} kh={kh:x} qh={qh:x} res_h={rh:x} coeff_h={ch:x}",
                            env.mi_row,
                            env.mi_col,
                            blk_row,
                            blk_col,
                            bsize,
                            tx_size,
                            tx_type,
                            env.skip_txfm as u8,
                            use_trellis as u8,
                            eob,
                            env.palette.is_some() as u8,
                            env.qm_level,
                            env.rows.dequant[0],
                            env.rows.dequant[1],
                            txb_skip_ctx,
                            dc_sign_ctx,
                            &ta[blk_col..blk_col + txw_unit],
                            &tl[blk_row..blk_row + txh_unit],
                            env.rdmult,
                            env.sharpness,
                            env.tune.iq_tuning,
                        );
                        aom_dsp::trace_out!(
                            "[peobw] mi({},{}) blk({},{}) cul={} eob={}",
                            env.mi_row,
                            env.mi_col,
                            blk_row,
                            blk_col,
                            ent_ctx,
                            eob,
                        );
                    }

                    // if (*eob) av1_inverse_transform_block into the recon plane.
                    // `recon[txb_off..]` already holds the prediction — C adds the
                    // dequantised residual into `pd->dst` at `dst_stride`, so the add
                    // lands in place and the tight-buffer round trip (one whole-block
                    // copy in, `txh` row copies out) was pure overhead.
                    if eob > 0 {
                        av1_inverse_transform_add_into(
                            &coeffs[coeffs.len() / 2..],
                            &mut recon[txb_off..],
                            env.ref_stride,
                            tx_type,
                            tx_size,
                            i32::from(env.bd),
                            eob as usize,
                            env.lossless,
                            &mut xq.inv,
                        );
                    }

                    // if (*eob == 0 && plane == 0) update_txk_array(.., DCT_DCT).
                    if eob == 0 {
                        update_txk_array(tx_type_map, map_stride, blk_row, blk_col, tx_size, 0);
                    }

                    // if (plane == AOM_PLANE_Y && xd->cfl.store_y) cfl_store_tx(..).
                    if let Some(ctx) = cfl.as_deref_mut() {
                        cfl_store_tx(
                            ctx,
                            recon,
                            env.ref_off,
                            env.ref_stride,
                            blk_row as i32,
                            blk_col as i32,
                            tx_size,
                            bsize,
                            env.mi_row,
                            env.mi_col,
                        );
                    }

                    // --- av1_set_txb_context (full-footprint memset) ---
                    for a in ta[blk_col..blk_col + txw_unit].iter_mut() {
                        *a = ent_ctx as i8;
                    }
                    for l in tl[blk_row..blk_row + txh_unit].iter_mut() {
                        *l = ent_ctx as i8;
                    }

                    txbs.push(TxbEncode {
                        tx_type,
                        eob,
                        txb_entropy_ctx: ent_ctx,
                        coeffs,
                        txb_skip_ctx,
                        dc_sign_ctx,
                    });
                    blk_col += txw_unit;
                }
                blk_row += txh_unit;
            }
            chunk_c += mu_w;
        }
        chunk_r += mu_h;
    }

    XQ_POOL_Y.with(|c| *c.borrow_mut() = xq);
    RESIDUAL_POOL_Y.with(|c| *c.borrow_mut() = residual);
    EncodeIntraPlaneOutcome { txbs, ta, tl }
}

/// The winner CHROMA mode-info fields the UV re-encode reads from `mbmi`
/// (the RD pick's outputs).
#[derive(Clone, Copy, Debug)]
pub struct UvWinner<'a> {
    /// `mbmi->uv_mode` (UV_PREDICTION_MODE; `UV_CFL_PRED == 13`).
    pub uv_mode: usize,
    /// `mbmi->angle_delta[PLANE_TYPE_UV]`, unscaled.
    pub angle_delta_uv: i32,
    /// `mbmi->cfl_alpha_idx` (read only when `uv_mode == UV_CFL_PRED`).
    pub cfl_alpha_idx: i32,
    /// `mbmi->cfl_alpha_signs` (the joint sign).
    pub cfl_alpha_signs: i32,
    /// Palette-UV state: when `Some`, per-txb prediction is the chroma
    /// colour-map fill (`av1_predict_intra_block`'s `use_palette` arm).
    pub palette: Option<crate::intra_uv_rd::PaletteUvPred<'a>>,
}

/// The per-call knobs of the UV re-encode arm (the `encode_b_args` slice the
/// chroma walk reads; the luma arm carries these inside [`EncodeIntraYEnv`]).
#[derive(Clone, Copy, Debug)]
pub struct UvEncodeParams {
    /// `av1_get_tx_size(plane, xd)` for the chroma plane
    /// ([`crate::intra_uv_rd::av1_get_tx_size_uv`] — both planes share it).
    pub tx_size: usize,
    /// `xd->mi[0]->skip_txfm` (0 throughout the KEY-frame intra path).
    pub skip_txfm: bool,
    /// `cpi->oxcf.algo_cfg.sharpness` (0 default).
    pub sharpness: i32,
    /// `cpi->optimize_seg_arr[mbmi->segment_id]`.
    pub enable_optimize_b: TrellisOptType,
    /// `dry_run == OUTPUT_ENABLED`.
    pub dry_run_output_enabled: bool,
    /// sf `tx_sf.use_chroma_trellis_rd_mult` — ALLINTRA/RT 1 (chroma
    /// trellis multiplier 13), usage GOOD 0 (multiplier 20). See
    /// [`trellis_rdmult_intra`].
    pub use_chroma_trellis_rd_mult: bool,
    /// `oxcf.tune_cfg` knobs ([`crate::TuneKnobs`]): the QM-PSNR trellis
    /// distortion metric + the IQ/SSIMULACRA2 trellis rshift.
    pub tune: crate::TuneKnobs,
}

/// `av1_encode_intra_block_plane(cpi, x, bsize, plane /* 1|2 */, dry_run,
/// enable_optimize_b)` (encodemb.c:801-823) — the CHROMA arm. See the module
/// docs for the delta vs the luma arm. The `plane && !xd->is_chroma_ref`
/// early return (encodemb.c:806) is the caller's gate; `env` carries the
/// block geometry/pixels exactly as for the UV RD walk ([`UvRdEnv`] — the
/// sub-8x8 mi rounding is baked into `ref_off`/`src_off`). `recon` is the
/// `plane` recon; `cfl` is the loaded CfL context (read only on the CfL
/// path — the luma re-encode/store must already have run, which the C
/// guarantees by plane order inside `encode_superblock`).
pub fn encode_intra_block_plane_uv(
    env: &UvRdEnv,
    winner: &UvWinner,
    prm: &UvEncodeParams,
    plane: usize,
    recon: &mut [u16],
    cfl: &mut CflCtx,
) -> EncodeIntraPlaneOutcome {
    debug_assert!(plane == 1 || plane == 2);
    let plane_bsize = get_plane_block_size(env.bsize, env.ss_x, env.ss_y);
    debug_assert!(plane_bsize < 22, "invalid chroma plane block");
    let tx_size = prm.tx_size;
    let (txw, txh) = (TXS_W[tx_size], TXS_H[tx_size]);
    let (txw_unit, txh_unit) = (txw >> 2, txh >> 2);
    // Plane 4x4 unit dims (mi_size_wide/high of the SUBSAMPLED plane bsize).
    let max_blocks_wide = MI_SIZE_WIDE_B[plane_bsize];
    let max_blocks_high = MI_SIZE_HIGH_B[plane_bsize];
    // Frame-edge clip (max_block_wide/high, chroma-subsampled): a partial edge
    // block codes only its in-frame chroma tx sub-blocks (the entropy stamp in
    // encode_sb clips identically so the txb list lines up). Context arrays stay
    // full plane-block size.
    let (blocks_wide_visible, blocks_high_visible, _mbr, _mbb) = max_block_units(
        env.mi_cols,
        env.mi_rows,
        env.mi_col,
        env.mi_row,
        MI_SIZE_WIDE_B[env.bsize] as i32,
        MI_SIZE_HIGH_B[env.bsize] as i32,
        MI_SIZE_WIDE_B[plane_bsize] * 4,
        MI_SIZE_HIGH_B[plane_bsize] * 4,
        env.ss_x,
        env.ss_y,
    );
    let pi = plane - 1;

    // Always seed ta/tl from the real above/left neighbour context (see the luma
    // arm's comment): they feed both the trellis and the WRITTEN txb_skip_ctx/
    // dc_sign_ctx, and the write path derives its ctx from the real context
    // regardless of the trellis (encodetxb.c:596-598). Gating on the trellis
    // zeroed the cross-block seed for coded-lossless (trellis-off) chroma.
    debug_assert!(max_blocks_wide <= 32 && max_blocks_high <= 32);
    let mut ta = [0i8; 32];
    let mut tl = [0i8; 32];
    crate::tx_search::copy_ctx(&mut ta, env.above_ctx[pi], max_blocks_wide);
    crate::tx_search::copy_ctx(&mut tl, env.left_ctx[pi], max_blocks_high);
    let use_trellis = is_trellis_used(prm.enable_optimize_b, prm.dry_run_output_enabled);

    // The facade's CfL state: outside cfl_rd_pick_alpha the DC-prediction
    // cache is off (`use_dc_pred_cache == 0`, nothing cached), so every txb
    // runs the fresh-DC + alpha-AC path.
    let mut dc_cache = CflDcCache::cleared();

    // Per-txb buffers hoisted out of the walk — see the luma twin above.
    let mut residual: Vec<i16> = RESIDUAL_POOL_UV.with(|c| core::mem::take(&mut *c.borrow_mut()));
    let mut xq = XQ_POOL_UV.with(|c| core::mem::take(&mut *c.borrow_mut()));
    // Exact-capacity reserve — see the luma twin.
    let mut txbs = TxbsVec::with_capacity(
        blocks_wide_visible.div_ceil(txw_unit) * blocks_high_visible.div_ceil(txh_unit),
    );
    // mu-64 chunk walk (see `encode_intra_block_plane_y`). The chroma unit is
    // `get_plane_block_size(BLOCK_64X64, ss_x, ss_y)` (encodemb.c:560-561) — at
    // 4:2:0 that is BLOCK_32X32 (mu = 8 chroma-mi = 64 luma-px), so both planes
    // chunk at the same 64-luma-px granularity. Degenerates to one chunk (plain
    // raster) for a plane block <= 64x64.
    let uv_unit_bsize = get_plane_block_size(12, env.ss_x, env.ss_y); // BLOCK_64X64
    let mu_w = MI_SIZE_WIDE_B[uv_unit_bsize].min(blocks_wide_visible);
    let mu_h = MI_SIZE_HIGH_B[uv_unit_bsize].min(blocks_high_visible);
    let mut chunk_r = 0usize;
    while chunk_r < blocks_high_visible {
        let unit_h = (chunk_r + mu_h).min(blocks_high_visible);
        let mut chunk_c = 0usize;
        while chunk_c < blocks_wide_visible {
            let unit_w = (chunk_c + mu_w).min(blocks_wide_visible);
            let mut blk_row = chunk_r;
            while blk_row < unit_h {
                let mut blk_col = chunk_c;
                while blk_col < unit_w {
                    // --- encode_block_intra ---
                    // av1_predict_intra_block_facade: predict INTO the recon plane
                    // (CfL arm applies the WINNER's signalled alphas).
                    let txb_off = env.ref_off[pi] + (blk_row * env.ref_stride + blk_col) * 4;
                    if let Some(pal) = &winner.palette {
                        // av1_predict_intra_block's use_palette arm (plane 1/2).
                        let colors = if plane == 1 {
                            pal.colors_u
                        } else {
                            pal.colors_v
                        };
                        let (x, y) = (blk_col * 4, blk_row * 4);
                        for r in 0..txh {
                            for c in 0..txw {
                                recon[txb_off + r * env.ref_stride + c] =
                                    colors[pal.map[(r + y) * pal.map_stride + c + x] as usize];
                            }
                        }
                    } else {
                        let mut cfl_predict;
                        let cfl_arg = if winner.uv_mode == UV_CFL_PRED {
                            cfl_predict = CflPredict {
                                ctx: cfl,
                                cache: &mut dc_cache,
                                alpha_idx: winner.cfl_alpha_idx,
                                joint_sign: winner.cfl_alpha_signs,
                            };
                            Some(&mut cfl_predict)
                        } else {
                            None
                        };
                        predict_uv_txb(
                            env,
                            recon,
                            plane,
                            winner.uv_mode,
                            winner.angle_delta_uv,
                            cfl_arg,
                            tx_size,
                            blk_row,
                            blk_col,
                            txb_off,
                        );
                    }

                    let mut tx_type = 0usize; // DCT_DCT
                    let (coeffs, eob, ent_ctx, txb_skip_ctx, dc_sign_ctx): (
                        TxbCoeffPair,
                        _,
                        _,
                        _,
                        _,
                    );
                    if prm.skip_txfm {
                        // *eob = 0; p->txb_entropy_ctx[block] = 0 (encodemb.c:722-724).
                        coeffs = TxbCoeffPair::new();
                        eob = 0u16;
                        ent_ctx = 0u8;
                        // Dead arm in the KEY intra envelope (skip_txfm asserted 0).
                        txb_skip_ctx = 0;
                        dc_sign_ctx = 0;
                    } else {
                        // av1_subtract_txb: the prediction stays in the recon plane
                        // and is read at `ref_stride` — the tight snapshot this
                        // replaced was a per-row copy out of `recon` feeding only this
                        // subtract. `residual` is fully overwritten before any read,
                        // so the Vec is grow-only and the live `txw*txh` is sliced
                        // per use (xform_quant asserts the len).
                        let src = if plane == 1 { env.src_u } else { env.src_v };
                        let src_txb_off =
                            env.src_off[pi] + (blk_row * env.src_stride + blk_col) * 4;
                        if residual.len() < txw * txh {
                            residual.resize(txw * txh, 0);
                        }
                        highbd_subtract_block(
                            txh,
                            txw,
                            &mut residual[..txw * txh],
                            txw,
                            &src[src_txb_off..],
                            env.src_stride,
                            &recon[txb_off..],
                            env.ref_stride,
                        );

                        // av1_get_tx_type PLANE_TYPE_UV intra arm.
                        tx_type = uv_intra_tx_type(
                            winner.uv_mode,
                            env.lossless,
                            tx_size,
                            env.reduced_tx_set_used,
                        );

                        if let Some(edge) = env.frame_edge {
                            let (cols, rows) = edge.visible(
                                (env.ss_x, env.ss_y),
                                (max_blocks_wide * 4, max_blocks_high * 4),
                                (blk_col, blk_row),
                                (txw, txh),
                            );
                            crate::border_pad::fill_residue_outside_frame(
                                &mut residual,
                                txw,
                                txw,
                                txh,
                                cols,
                                rows,
                                tx_type,
                            );
                        }

                        // quant_idx: use_trellis ? FP : (USE_B_QUANT_NO_TRELLIS ? B : FP).
                        let kind = if use_trellis {
                            QuantKind::Fp
                        } else {
                            QuantKind::B
                        };
                        let rows = if plane == 1 { env.rows_u } else { env.rows_v };
                        let mut qp = QuantParams::from_plane_rows(rows, kind, env.bd, env.lossless);
                        if let Some(level) = env.qm_levels {
                            qp = qp.with_qm(level[plane], plane);
                            if prm.tune.use_qm_dist_metric {
                                qp = qp.with_qm_dist_metric();
                            }
                        }
                        if use_trellis {
                            let bctx = BlockContext {
                                above: &ta[blk_col..],
                                left: &tl[blk_row..],
                                plane,
                                plane_bsize,
                            };
                            let opt = OptimizeInputs {
                                cost: env.coeff_costs,
                                rdmult: trellis_rdmult_intra(
                                    env.rdmult,
                                    prm.sharpness,
                                    env.bd,
                                    plane,
                                    prm.use_chroma_trellis_rd_mult,
                                    prm.tune.iq_tuning,
                                ),
                                sharpness: prm.sharpness,
                            };
                            let r = crate::xform_quant_optimize_split_into(
                                &residual[..txw * txh],
                                tx_size,
                                tx_type,
                                kind,
                                &qp,
                                &qp,
                                &bctx,
                                &opt,
                                &mut xq,
                            );
                            // `xq`'s Vecs are grow-only scratch — `coeff_pair` copies
                            // the whole range, so slice to the live `n_coeffs`.
                            let n = txb_wide(tx_size) * txb_high(tx_size);
                            coeffs = coeff_pair(&xq.qcoeff[..n], &xq.dqcoeff[..n]);
                            eob = r.eob;
                            ent_ctx = r.txb_entropy_ctx;
                            txb_skip_ctx = r.txb_skip_ctx;
                            dc_sign_ctx = r.dc_sign_ctx;
                        } else {
                            let r = crate::xform_quant_into(
                                &residual[..txw * txh],
                                tx_size,
                                tx_type,
                                kind,
                                &qp,
                                false,
                                &mut xq,
                            );
                            let n = txb_wide(tx_size) * txb_high(tx_size);
                            coeffs = coeff_pair(&xq.qcoeff[..n], &xq.dqcoeff[..n]);
                            eob = r.eob;
                            ent_ctx = r.txb_entropy_ctx;
                            let (sc, dc) = get_txb_ctx(
                                plane_bsize,
                                tx_size,
                                plane,
                                &ta[blk_col..],
                                &tl[blk_row..],
                            );
                            txb_skip_ctx = sc as usize;
                            dc_sign_ctx = dc as usize;
                        }
                    }

                    // if (*eob) av1_inverse_transform_block into the recon plane —
                    // `recon[txb_off..]` already holds the prediction; C adds into
                    // `pd->dst` at `dst_stride`, so the add lands in place.
                    if eob > 0 {
                        av1_inverse_transform_add_into(
                            &coeffs[coeffs.len() / 2..],
                            &mut recon[txb_off..],
                            env.ref_stride,
                            tx_type,
                            tx_size,
                            i32::from(env.bd),
                            eob as usize,
                            env.lossless,
                            &mut xq.inv,
                        );
                    }

                    // plane != 0: NO update_txk_array reset, NO cfl_store_tx.

                    // --- av1_set_txb_context (full-footprint memset) ---
                    for a in ta[blk_col..blk_col + txw_unit].iter_mut() {
                        *a = ent_ctx as i8;
                    }
                    for l in tl[blk_row..blk_row + txh_unit].iter_mut() {
                        *l = ent_ctx as i8;
                    }

                    txbs.push(TxbEncode {
                        tx_type,
                        eob,
                        txb_entropy_ctx: ent_ctx,
                        coeffs,
                        txb_skip_ctx,
                        dc_sign_ctx,
                    });
                    blk_col += txw_unit;
                }
                blk_row += txh_unit;
            }
            chunk_c += mu_w;
        }
        chunk_r += mu_h;
    }

    XQ_POOL_UV.with(|c| *c.borrow_mut() = xq);
    RESIDUAL_POOL_UV.with(|c| *c.borrow_mut() = residual);
    EncodeIntraPlaneOutcome { txbs, ta, tl }
}
