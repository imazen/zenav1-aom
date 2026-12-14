//! KEY-frame tile reconstruction driver — the first aom-rs layer that turns
//! entropy-coded tile bytes into decoded pixels.
//!
//! This crate composes the already-bit-exact building blocks into libaom's
//! decode interleave (`av1/decoder/decodeframe.c`):
//!
//! - partition walk: `decode_partition` — [`aom_dsp::entropy::partition::read_partition`]
//!   per node with the threaded above/left partition context, dispatching leaf
//!   blocks in the exact `DEC_BLOCK` order (all 10 partition types);
//! - per leaf (`parse_decode_block`): mode-info decode
//!   ([`aom_dsp::entropy::partition::read_mb_modes_kf`]) followed by, per plane-0
//!   transform block in raster order (`decode_token_recon_block`, intra path):
//!   coefficient decode ([`aom_dsp::txb::read_coeffs_txb_full`] with
//!   [`aom_dsp::txb::get_txb_ctx`] neighbour contexts) **then** intra prediction
//!   ([`aom_dsp::entropy::partition::intra_avail`] +
//!   [`aom_dsp::intra::predict_intra_high`] into the reconstruction plane) **then**
//!   dequant + inverse transform + add ([`aom_dsp::recon::reconstruct_txb`]) — the
//!   read → predict → reconstruct per-txb interleave `decode_token_recon_block`
//!   uses (prediction of a block reads reconstructed pixels of previously
//!   decoded blocks, so the interleave is load-bearing);
//! - tile loop: `decode_tile_kf` — the SB row/col walk with the C's context
//!   lifetimes (above contexts zeroed once per tile, left contexts zeroed per
//!   SB row, `av1_reset_entropy_context` on skip blocks,
//!   `av1_set_entropy_contexts` frame-edge clipping).
//!
//! # Scope (honest limits of this cut)
//!
//! - **KEY frames AND inter frames.** (This bullet used to read "KEY frame,
//!   intra only. No inter path, no motion compensation." — it was left behind
//!   by the inter landing and is corrected here, 2026-08-06.) The inter path
//!   lives in this file: [`decode_frame_tiles_inter`], [`InterFrameCfg`],
//!   [`RefFrame`], `TileKf::decode_block_inter`, the OBMC blends, interintra,
//!   and the warp helpers. Measured envelope, per `docs/inter/INTER_DECODE_ENVELOPE.md`
//!   and `tests/{animated_avif,inter_real_frame}.rs`: 8/8 animated-AVIF corpus
//!   tracks / 40/40 shown frames byte-exact, plus a 352x288 conformance P-frame
//!   with SIMPLE + OBMC + WARPED_CAUSAL + interintra + intra-in-inter + var-tx.
//!   **Still refused, fail-loud rather than wrong**: sub-pel motion
//!   compensation above 8-bit (the sub-pel filter chain runs on a u8 scratch),
//!   so a 10/12-bit frame with a nonzero MV errors out.
//!   The `Kf` in `TileKf` / [`KfTileConfig`] / [`KfFrameContext`] and their
//!   siblings is likewise historical: those types serve both frame kinds.
//! - **All three planes reconstructed.** `monochrome = true` decodes luma only
//!   (a complete real configuration); otherwise the U/V planes are fully
//!   reconstructed at 4:4:4, 4:2:2, or 4:2:0 ([`KfTileConfig::subsampling_x`]/
//!   [`KfTileConfig::subsampling_y`]): per-block `is_chroma_reference` (sub-8x8
//!   blocks share one chroma block, coded on the group's bottom-right member,
//!   covering the merged area from the parity-adjusted plane origin), the
//!   whole-block chroma transform (`av1_get_max_uv_txsize`), chroma
//!   coefficients on the per-plane entropy-context arrays, UV intra prediction
//!   (`get_uv_mode`, chroma availability/`scale_chroma_bsize` geometry, the
//!   chroma-neighbour edge-filter type), and chroma-from-luma: reconstructed
//!   luma is stored per txb ([`aom_dsp::intra::cfl::cfl_store_tx`],
//!   `store_cfl_required` — non-reference members always store), and
//!   `UV_CFL_PRED` blocks add the alpha-scaled zero-mean AC on the DC
//!   prediction ([`aom_dsp::intra::cfl::cfl_predict_block`]). Chroma transform
//!   types are not coded (mode-implied, ext-tx-set demoted).
//! - **Frame tx mode ([`KfTileConfig::tx_mode`])**: `TX_MODE_LARGEST` (per-block
//!   `tx_size = max_txsize_rect_lookup[bsize]`, no tx-size bits) **and**
//!   `TX_MODE_SELECT` — the per-block tx-size depth symbol on
//!   `tx_size_cdf[bsize_to_tx_size_cat][get_tx_size_context]` (`read_tx_size` →
//!   `read_selected_tx_size`, `decodeframe.c`; intra blocks code it even when
//!   skipped), with the `above_txfm_context`/`left_txfm_context` byte arrays
//!   (init 64 per tile / per SB row, stamped full-footprint by `set_txfm_ctxs`
//!   after every block, `parse_decode_block` order). Under SELECT a block's tx
//!   grid is real: the within-block multi-txb interleave (later txbs predict
//!   from earlier txbs' reconstruction *inside* the block) is exercised
//!   non-degenerately. `ONLY_4X4` is out of scope: in C it only arises with
//!   `coded_lossless` (off in this cut), where `read_tx_size`'s lossless
//!   branch — not modelled here — is what produces TX_4X4 everywhere.
//! - **Full FRAME_CONTEXT context selection** for every symbol this path codes:
//!   the driver keeps a per-mi mode-info grid ([`MiNbrKf`]: y mode +
//!   skip_txfm, stamped over each block's frame-cropped footprint like the C
//!   mi grid) and hands the `xd->above_mbmi` / `xd->left_mbmi` neighbours to
//!   [`aom_dsp::entropy::partition::read_mb_modes_kf_fc`], which picks each
//!   symbol's CDF instance from the [`KfFrameContext`] arrays exactly as
//!   `read_intra_frame_mode_info` does (kf_y by neighbour intra-mode
//!   contexts, skip by neighbour skip flags, angle deltas by coded mode on
//!   ONE shared array, uv by `[cfl_allowed][y_mode]`, filter-intra by bsize
//!   with the real mode-dependent gate). The same grid feeds `get_filt_type`
//!   (smooth-neighbour edge-filter selection). In the coefficient loop the
//!   luma tx-type CDF is selected per txb as
//!   `intra_ext_tx_cdf[eset][square_tx_size][intra_dir]` (`av1_read_tx_type`),
//!   with `intra_dir = fimode_to_intradir[..]` for filter-intra blocks.
//! - **Delta-q ([`KfTileConfig::delta_q_present`])**: the per-superblock
//!   delta-qindex is decoded at each SB's upper-left coded block
//!   (`read_delta_qindex` inside the mode-info read, with the normative
//!   `clamp(base + reduced * delta_q_res, 1, MAXQ)` carry update of
//!   `read_delta_q_params`, decodemv.c), and every coded block's dequant is
//!   then recomputed from the running `current_base_qindex` exactly as
//!   `parse_decode_block` does (decodeframe.c): per plane,
//!   `[av1_dc_quant_QTX(cur_q, dc_delta, bd), av1_ac_quant_QTX(cur_q,
//!   ac_delta, bd)]` with the frame's per-plane dc/ac deltas
//!   (`y_dc_delta_q`; `u_dc/u_ac`; `v_dc/v_ac` — Y's AC never takes a delta)
//!   via [`plane_dequants`]. Without delta-q the same formula runs once at
//!   the frame level (`setup_segmentation_dequant`, segment 0). The tx-type
//!   signalling gate stays frame-level (`av1_read_tx_type` reads
//!   `xd->qindex[segment_id]`, not the delta-modified carry). Delta-LF
//!   ([`KfTileConfig::delta_lf_present`], single or multi) is decoded and its
//!   clamped carries are threaded through every block's mode info; the
//!   TILE decoder itself does not filter (like C), but `frame.rs`'s
//!   deblock stage reads `delta_lf_from_base`/`delta_lf[]` from the block
//!   records when it filters the frame.
//! - **Segmentation ([`KfTileConfig::seg`])**: per-block segment ids are
//!   decoded exactly as `read_intra_segment_id` (pre- or post-skip by
//!   `segid_preskip`; a post-skip skipped block takes the spatial
//!   prediction), with the spatial-pred context over a current-frame
//!   segment-id map (`av1_get_spatial_seg_pred`, stamped per block like
//!   `set_segment_id`); `SEG_LVL_ALT_Q` shifts each coded block's dequant
//!   through `av1_get_qindex` (composing with the delta-q carry exactly as
//!   `parse_decode_block` recomputes `seg_dequant_QTX`), and the tx-type
//!   signalling gate reads the per-segment frame-level qindex. `SEG_LVL_SKIP`
//!   forces the skip flag. Lossless SEGMENTS (`xd->lossless[i]`, forced
//!   TX_4X4 + WHT) are out of scope and asserted away.
//! - **Superblock size ([`KfTileConfig::sb_size_128`])**: BOTH 64x64 and
//!   128x128 (`seq_params->use_128x128_superblock`). The flag sets the
//!   per-tile `mib_size` (16 or 32 mi/side) and the partition-tree root
//!   ([`BLOCK_64X64`] / [`BLOCK_128X128`]); the tile SB row/col walk steps
//!   by it, the CDEF per-64x64-unit strength index goes 4-way within a 128
//!   SB (`read_cdef`'s `cdef_transmitted[4]`), and the loop-restoration
//!   corners-in-sb reader sees the 32-mi SB extent. (RU size and CDEF's own
//!   64x64 filter-block granularity are independent of this flag.)
//! - **PALETTE** (`KfTileConfig::allow_screen_content_tools`): per-block
//!   `av1_allow_palette`-gated flags/size/colours ([`read_mb_modes_kf_fc`]) +
//!   the colour-index map tokens (a separate step after mode-info, mirroring
//!   `av1_visit_palette` — [`get_block_dimensions`] +
//!   [`decode_color_map_tokens`]) + reconstruction (a palette tx block's
//!   pixels come from the map indexing the palette, bypassing ordinary intra
//!   prediction only — the residual add is unaffected). A palette-neighbour
//!   grid ([`PaletteNbrKf`], mirrors [`MiNbrKf`]) feeds the colour cache;
//!   only allocated on screen-content frames.
//! - **`disable_cdf_update` supported**: `cfg.disable_cdf_update` sets
//!   `dec.allow_update_cdf = !disable_cdf_update`, so when the flag is set the
//!   symbol reader ([`aom_dsp::entropy::read_symbol`]) leaves every CDF at its
//!   loaded/initial value for the whole tile (no post-decode adaptation); the
//!   flag-off path adapts unconditionally and stays byte-identical.
//! - **Intra block copy and quantization matrices are IMPLEMENTED.** (This
//!   bullet used to list both as "Off / fixed in this cut"; corrected
//!   2026-08-06.) IntraBC: [`KfTileConfig::allow_intrabc`], the DV grids
//!   (`MiDvGrid` / `DvGrid`) and `intrabc_chroma_predict`. QM:
//!   `frame_qm_levels` / `block_qm_level` select a per-block inverse matrix
//!   through [`crate::qm::iqmatrix`], folded into the dequant at every txb
//!   site — flat dequant only when the frame signals no matrix.
//! - **No in-tile loop filters**: this driver returns the PRE-FILTER
//!   reconstruction, like C's tile decode. The whole post-filter pipeline runs
//!   frame-wide afterwards in `frame.rs` — `frame::run_post_filters`
//!   applies deblocking, CDEF, superres and loop restoration in libaom's order.
//!   (The old text said "CDEF/restoration stay unapplied"; that stopped being
//!   true when `run_post_filters` landed.) CDEF *strengths* are entropy-decoded
//!   here, and delta-LF levels are carried as documented above.
//! - Frame dimensions are whole mode-info (4px) units; non-multiple-of-SB sizes
//!   are supported (partition edge gathers + `max_block_wide/high` txb clipping
//!   + `av1_set_entropy_contexts` edge zeroing).
//!
//! # Validation
//!
//! The write side of every symbol here is byte-identical to C libaom, so the
//! full-tile encode→decode roundtrip in `tests/tile_roundtrip.rs` (a mirror
//! mini-encoder driving the same walk with the write-side counterparts and its
//! own prediction→residual→quantize→reconstruct feedback loop) pins this driver
//! to the C decoder: byte-identical reconstruction planes, lockstep CDF arenas,
//! and per-leaf mode-info equality.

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

extern crate alloc;

mod config;
mod error;
mod inter;
mod intra;
pub use config::{AllocMode, DEFAULT_MAX_DECODE_PIXELS, DecodeConfig, DecodeLimits};
pub use error::{DecodeError, LimitKind};

/// Whether this build compiled the `experimental-video` inter-prediction
/// extensions (docs/HANDOFF-EXPERIMENTAL-VIDEO.md). `false` on the default
/// build: the highbd sub-pel, scaled-reference and compound families then
/// still refuse by name ([`DecodeError::UnsupportedFeature`]); `true` routes
/// them at the existing aom-dsp kernels. Tests read this instead of their own
/// crate's `cfg!(feature)` — feature unification means a `--features
/// zenav1-aom-decode/experimental-video` workspace build does NOT set the same
/// cfg in a test that merely links the crate.
pub const EXPERIMENTAL_VIDEO: bool = cfg!(feature = "experimental-video");

use enough::StopReason;

/// Adapt an optional [`enough::Stop`] token to [`how_far::Pulse`] on the stack
/// without heap allocation.
pub(crate) fn with_stop_pulse<R>(
    stop: Option<&dyn enough::Stop>,
    f: impl FnOnce(Option<&dyn how_far::Pulse>) -> R,
) -> R {
    let wrapped = stop.map(how_far::StopOnly::borrowed);
    f(wrapped.as_ref().map(|w| w as &dyn how_far::Pulse))
}

// Crate-boundary info for located decode and pixel-view errors.
#[cfg(any(feature = "whereat", feature = "zenpixels"))]
whereat::define_at_crate_info!();

pub mod frame;
#[cfg(feature = "zenpixels")]
mod pixels;

// ---------------------------------------------------------------------------
// INTERNALS. `frame` above, plus the `config`/`error` re-exports, are THE public
// API: measured 2026-09-09, the only external consumer (zenavif) uses exactly
// `aom_decode::frame` and those types. The modules below are implementation
// detail that in-workspace crates and this crate's own tests reach into, so
// they are `pub` only under `__internals` -- see that feature's doc comment in
// Cargo.toml for why a never-disabled feature is worse than no feature at all.
// ---------------------------------------------------------------------------
#[cfg(feature = "__internals")]
pub mod film_grain;
#[cfg(not(feature = "__internals"))]
#[allow(dead_code)]
pub(crate) mod film_grain;
#[cfg(feature = "__internals")]
pub mod plane;
#[cfg(not(feature = "__internals"))]
#[allow(dead_code)]
pub(crate) mod plane;
#[cfg(feature = "__internals")]
pub mod superres;
#[cfg(not(feature = "__internals"))]
#[allow(dead_code)]
pub(crate) mod superres;

#[cfg(feature = "__internals")]
pub use plane::ReconPlane;
#[cfg(not(feature = "__internals"))]
pub(crate) use plane::ReconPlane;

// `pub` (doc-hidden) so the encode-side differential tests can name the
// decode-side selector. Both QM tables now live in ONE place — `aom_dsp::quant`
// owns the forward `wt_matrix_ref` and inverse `iwt_matrix_ref` bases and the
// `av1_qm_init` packing — and this module is a thin decode-side alias for the
// inverse half. Only `iqmatrix` is exposed.
#[doc(hidden)]
#[cfg(feature = "__internals")]
pub mod qm;
#[cfg(not(feature = "__internals"))]
pub(crate) mod qm;

use aom_dsp::entropy::cdf::read_symbol;
use aom_dsp::recon::{ReconScratch, reconstruct_txb_into};

/// Lossless residual reconstruction: dequantize the 4x4 coefficient block (flat,
/// qindex-0 dequant) and add the inverse 4x4 Walsh–Hadamard transform onto the
/// prediction already in `dst` — the `xd->lossless` arm of
/// `av1_inverse_transform_block` (forced `TX_4X4` + WHT). Mirrors
/// [`reconstruct_txb`] but swaps `av1_inv_txfm2d_add` for the WHT; the caller
/// gates on `eob > 0` (skip blocks reconstruct to the prediction alone).
fn reconstruct_txb_wht(
    dst: &mut [u16],
    stride: usize,
    qcoeff: &[i32],
    dequant: [i16; 2],
    eob: usize,
    bd: i32,
) {
    // TX_4X4: area 16, tx_scale 0, no quant matrix. dequant_txb reproduces the C
    // decoder's dqcoeff exactly (same 20/24-bit masks + bitdepth clamp).
    let mut dqcoeff = [0i32; 16];
    aom_dsp::txb::dequant_txb(qcoeff, &mut dqcoeff, TX_4X4_IDX, dequant, None, bd);
    aom_dsp::transform::inv_txfm2d::av1_highbd_iwht4x4_add(&dqcoeff, dst, stride, eob, bd);
}

/// bd8 lowbd twin of [`reconstruct_txb_wht`]: the same dequant (bd fixed at 8)
/// feeding the byte-identity-proven u8 WHT add
/// ([`aom_dsp::transform::inv_txfm2d::av1_iwht4x4_add_u8`]).
fn reconstruct_txb_wht_u8(
    dst: &mut [u8],
    stride: usize,
    qcoeff: &[i32],
    dequant: [i16; 2],
    eob: usize,
) {
    let mut dqcoeff = [0i32; 16];
    aom_dsp::txb::dequant_txb(qcoeff, &mut dqcoeff, TX_4X4_IDX, dequant, None, 8);
    aom_dsp::transform::inv_txfm2d::av1_iwht4x4_add_u8(&dqcoeff, dst, stride, eob);
}

/// Run an intra-prediction kernel that reads the neighbour APRON of the block
/// at `off` — the top-left corner, the above row (`n_top + max(n_tr, 0)` px
/// from `off - stride`), and the left column (`n_left + max(n_bl, 0)` px from
/// `off - 1`) — against a [`ReconPlane`]. `HighBd`: the kernel reads the plane
/// directly (structurally the pre-refactor call). `LowBd` (Phase A
/// delegation): exactly the apron's read set is widened into a compact
/// `(1 + left_extent) x (1 + top_extent)` rectangle whose origin is the corner
/// pixel, and the kernel runs on it with `ref_off = W + 1` — every index the
/// intra edge assembly can touch (`assemble_dir_edges` / `assemble_nd_edges`:
/// all plane reads are gated on `n_top > 0` / `n_left > 0`) maps into the
/// copied set, so the prediction is byte-identical.
fn with_wide_apron<R>(
    plane: &ReconPlane,
    off: usize,
    stride: usize,
    n_top: usize,
    n_tr: i32,
    n_left: usize,
    n_bl: i32,
    tmp: &mut Vec<u16>,
    f: impl FnOnce(&[u16], usize, usize) -> R,
) -> R {
    match plane {
        ReconPlane::HighBd(p) => f(p, off, stride),
        ReconPlane::LowBd(p) => {
            let w = 1 + n_top + n_tr.max(0) as usize;
            let h = 1 + n_left + n_bl.max(0) as usize;
            let need = (w * h).max(w + 2);
            if tmp.len() < need {
                tmp.resize(need, 0);
            }
            if n_top > 0 {
                let aoff = off - stride;
                for (d, &v) in tmp[1..w].iter_mut().zip(&p[aoff..aoff + w - 1]) {
                    *d = v as u16;
                }
            }
            if n_left > 0 {
                let loff = off - 1;
                for i in 0..h - 1 {
                    tmp[(i + 1) * w] = p[loff + i * stride] as u16;
                }
            }
            if n_top > 0 && n_left > 0 {
                tmp[0] = p[off - stride - 1] as u16;
            }
            f(&tmp[..need], w + 1, w)
        }
    }
}

/// [`cfl_store_tx`] against a [`ReconPlane`] luma plane. `HighBd`: direct.
/// `LowBd` (Phase A delegation): the tx block's `w x h` luma rectangle — the
/// store's exact read set (`cfl_store` reads `TX_W x TX_H` at
/// `block_off + ((row * stride + col) << 2)`) — is widened into `tmp` laid out
/// so the same `(row, col)` offset arithmetic lands on it with `block_off = 0`
/// and `stride = w`; the store (subsample + surface tracking) then runs
/// unchanged, byte-identical.
#[allow(clippy::too_many_arguments)]
fn cfl_store_tx_any(
    cfl: &mut CflCtx,
    luma: &ReconPlane,
    block_off: usize,
    stride: usize,
    row: i32,
    col: i32,
    tx_size: usize,
    bsize: usize,
    mi_row: i32,
    mi_col: i32,
    tmp: &mut Vec<u16>,
) {
    match luma {
        ReconPlane::HighBd(p) => cfl_store_tx(
            cfl, p, block_off, stride, row, col, tx_size, bsize, mi_row, mi_col,
        ),
        ReconPlane::LowBd(p) => {
            let w = TX_SIZE_WIDE[tx_size];
            let h = TX_SIZE_HIGH[tx_size];
            let in_off = block_off + ((row as usize * stride + col as usize) << 2);
            let in_off_tmp = (row as usize * w + col as usize) << 2;
            let need = in_off_tmp + h * w;
            if tmp.len() < need {
                tmp.resize(need, 0);
            }
            for r in 0..h {
                let s = in_off + r * stride;
                let d = in_off_tmp + r * w;
                for (dst, &v) in tmp[d..d + w].iter_mut().zip(&p[s..s + w]) {
                    *dst = v as u16;
                }
            }
            cfl_store_tx(
                cfl,
                &tmp[..need],
                0,
                w,
                row,
                col,
                tx_size,
                bsize,
                mi_row,
                mi_col,
            );
        }
    }
}
use aom_dsp::entropy::dec::OdEcDec;
use aom_dsp::entropy::dv_ref::{
    DV_NBR_SLOTS, DvGrid, DvNbr, DvNbrPacked, DvTileBounds, NONE_FRAME, assign_and_validate_dv,
    find_dv_ref_mvs, find_inter_mv_refs, find_samples, select_samples,
};
use aom_dsp::entropy::partition::{
    KfBlockState, KfFrameContext, MbModeInfoKf, MiNbrKf, PaletteNbrKf, TXFM_CTX_INIT, TxMode,
    allow_palette as av1_allow_palette, bsize_to_max_depth, bsize_to_tx_size_cat,
    decode_color_map_tokens, depth_to_tx_size, get_block_dimensions, get_partition_subsize,
    get_plane_block_size, get_tx_size_context, get_uv_mode, intra_avail, is_cfl_allowed,
    partition_cdf_length, partition_plane_context, read_mb_modes_kf_fc, read_partition,
    read_selected_tx_size, set_txfm_ctxs, spatial_seg_pred, tx_size_from_tx_mode,
    txfm_partition_context, txfm_partition_update, update_ext_partition_context,
};
use aom_dsp::intra::cfl::{CflCtx, cfl_predict_block, cfl_store_tx};
use aom_dsp::intra::{predict_intra_high, predict_intra_u8};
use aom_dsp::quant::{
    MAX_SEGMENTS, SEG_LVL_MAX, SEG_LVL_SKIP, Segmentation, av1_ac_quant_qtx, av1_dc_quant_qtx,
    av1_get_qindex,
};
use aom_dsp::recon::reconstruct_txb_u8_into;
use aom_dsp::txb::{
    ext_tx_derive, get_txb_ctx, read_coeffs_txb_full, txb_entropy_context, txb_high, txb_wide,
};

#[cfg(feature = "__internals")]
pub use tile_internals::*;
#[cfg(not(feature = "__internals"))]
#[allow(unused_imports)]
pub(crate) use tile_internals::*;

#[cfg_attr(not(feature = "__internals"), allow(dead_code))]
mod tile_internals {
    use super::*;

    // ---- spec constants (av1/common/common_data.h) --------------------------------

    /// `mi_size_wide[BLOCK_SIZES_ALL]`: block width in 4x4 mode-info units.
    pub const MI_SIZE_WIDE: [i32; 22] = [
        1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 1, 4, 2, 8, 4, 16,
    ];
    /// `mi_size_high[BLOCK_SIZES_ALL]`: block height in 4x4 mode-info units.
    pub const MI_SIZE_HIGH: [i32; 22] = [
        1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 4, 1, 8, 2, 16, 4,
    ];
    /// `block_size_wide[BLOCK_SIZES_ALL]`: block width in pixels.
    pub const BLOCK_SIZE_WIDE: [i32; 22] = [
        4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64, 128, 128, 4, 16, 8, 32, 16, 64,
    ];
    /// `block_size_high[BLOCK_SIZES_ALL]`: block height in pixels.
    pub const BLOCK_SIZE_HIGH: [i32; 22] = [
        4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64, 32, 64, 128, 64, 128, 16, 4, 32, 8, 64, 16,
    ];
    /// `max_txsize_rect_lookup[BLOCK_SIZES_ALL]`: the largest (rectangular) transform
    /// for each block size — the per-block `tx_size` under `TX_MODE_LARGEST`
    /// (`tx_size_from_tx_mode`, no tx-size bits coded).
    pub const MAX_TXSIZE_RECT_LOOKUP: [usize; 22] = [
        0, 5, 6, 1, 7, 8, 2, 9, 10, 3, 11, 12, 4, 4, 4, 4, 13, 14, 15, 16, 17, 18,
    ];
    /// `tx_size_wide[TX_SIZES_ALL]` / `tx_size_high[TX_SIZES_ALL]`: transform pixels.
    pub const TX_SIZE_WIDE: [usize; 19] = [
        4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64,
    ];
    /// `tx_size_high[TX_SIZES_ALL]`: transform height in pixels.
    pub const TX_SIZE_HIGH: [usize; 19] = [
        4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16,
    ];
    /// `tx_size_wide_unit` / `tx_size_high_unit`: transform dims in 4x4 mi units.
    pub const TX_SIZE_WIDE_UNIT: [usize; 19] =
        [1, 2, 4, 8, 16, 1, 2, 2, 4, 4, 8, 8, 16, 1, 4, 2, 8, 4, 16];
    /// `tx_size_high_unit[TX_SIZES_ALL]`: transform height in 4x4 mi units.
    pub const TX_SIZE_HIGH_UNIT: [usize; 19] =
        [1, 2, 4, 8, 16, 2, 1, 4, 2, 8, 4, 16, 8, 4, 1, 8, 2, 16, 4];

    /// `BlockSize` discriminant for 8x8 (libaom `BLOCK_*` order).
    pub const BLOCK_8X8: usize = 3;
    /// `BlockSize` discriminant for 64x64.
    pub const BLOCK_64X64: usize = 12;
    /// `BlockSize` discriminant for 128x128.
    pub const BLOCK_128X128: usize = 15;

    /// `PARTITION_TYPE` discriminant `PARTITION_NONE` (libaom order).
    pub const PARTITION_NONE: usize = 0;
    /// `PARTITION_TYPE` discriminant `PARTITION_HORZ` (libaom order).
    pub const PARTITION_HORZ: usize = 1;
    /// `PARTITION_TYPE` discriminant `PARTITION_VERT` (libaom order).
    pub const PARTITION_VERT: usize = 2;
    /// `PARTITION_TYPE` discriminant `PARTITION_SPLIT` (libaom order).
    pub const PARTITION_SPLIT: usize = 3;
    /// `PARTITION_TYPE` discriminant `PARTITION_HORZ_A` (libaom order).
    pub const PARTITION_HORZ_A: usize = 4;
    /// `PARTITION_TYPE` discriminant `PARTITION_HORZ_B` (libaom order).
    pub const PARTITION_HORZ_B: usize = 5;
    /// `PARTITION_TYPE` discriminant `PARTITION_VERT_A` (libaom order).
    pub const PARTITION_VERT_A: usize = 6;
    /// `PARTITION_TYPE` discriminant `PARTITION_VERT_B` (libaom order).
    pub const PARTITION_VERT_B: usize = 7;
    /// `PARTITION_TYPE` discriminant `PARTITION_HORZ_4` (libaom order).
    pub const PARTITION_HORZ_4: usize = 8;
    /// `PARTITION_TYPE` discriminant `PARTITION_VERT_4` (libaom order).
    pub const PARTITION_VERT_4: usize = 9;

    /// `PREDICTION_MODE::DC_PRED`.
    pub const DC_PRED: i32 = 0;
    pub(super) const SMOOTH_PRED: i32 = 9;
    pub(super) const SMOOTH_H_PRED: i32 = 11;
    /// `UV_CFL_PRED` (enums.h): the chroma-from-luma UV mode.
    pub const UV_CFL_PRED: i32 = 13;
    /// `ANGLE_STEP`: coded angle deltas scale by 3 degrees.
    pub const ANGLE_STEP: i32 = 3;

    /// The 64x64-superblock mi count (16 mi/side) — `mi_size_high[BLOCK_64X64]`.
    /// [`KfTileConfig::sb_size_128`] selects the LIVE per-tile value (16 or 32);
    /// this constant is the 64x64 default/fallback used where the config isn't
    /// in scope.
    pub(super) const SB_MI: i32 = 16;

    // ---- chroma spec helpers (av1_common_int.h / blockd.h / reconintra.c) ------------

    /// `is_chroma_reference` (av1_common_int.h): does this block carry the chroma
    /// information for its (possibly shared) chroma area? With subsampling, blocks
    /// with an odd mi count on that axis are chroma-referenced only at odd mi
    /// positions (the bottom/right member of the group codes the merged chroma).
    pub fn is_chroma_reference(
        mi_row: i32,
        mi_col: i32,
        bsize: usize,
        ss_x: usize,
        ss_y: usize,
    ) -> bool {
        let bw = MI_SIZE_WIDE[bsize];
        let bh = MI_SIZE_HIGH[bsize];
        ((mi_row & 0x01) != 0 || (bh & 0x01) == 0 || ss_y == 0)
            && ((mi_col & 0x01) != 0 || (bw & 0x01) == 0 || ss_x == 0)
    }

    /// `av1_get_adjusted_tx_size` (blockd.h): 64-wide/high transforms clamp to 32
    /// on that axis for chroma (and other adjusted-size users).
    pub fn adjusted_tx_size(tx_size: usize) -> usize {
        match tx_size {
            4 | 11 | 12 => 3, // TX_64X64 / TX_32X64 / TX_64X32 -> TX_32X32
            18 => 10,         // TX_64X16 -> TX_32X16
            17 => 9,          // TX_16X64 -> TX_16X32
            t => t,
        }
    }

    /// `av1_get_max_uv_txsize` (blockd.h): the chroma transform size — the largest
    /// rectangular transform of the chroma plane block size, 64-clamped. This is
    /// the whole-block chroma `tx_size` (`av1_get_tx_size(plane > 0)`, lossless off).
    ///
    /// # Panics
    ///
    /// `(bsize, ss_x, ss_y)` must have a valid chroma plane size — not the
    /// `BLOCK_INVALID` (255) hole in `av1_ss_size_lookup`, which exists only for
    /// 4:2:2 (and the unreachable 4:4:0). That is a CORRUPT-FRAME condition, not an
    /// internal invariant: `decode_mbmi_block` (decodeframe.c:393-401) rejects it
    /// with `AOM_CODEC_CORRUPT_FRAME` and this decoder rejects it in
    /// `decode_partition` / `decode_block`, so callers driving this from an
    /// untrusted bitstream must reject it too. The `debug_assert_ne!` this replaces
    /// was compiled out in release builds, leaving an anonymous "index out of
    /// bounds" as the only diagnostic; this is the same bounds check, named.
    pub fn max_uv_txsize(bsize: usize, ss_x: usize, ss_y: usize) -> usize {
        let plane_bsize = get_plane_block_size(bsize, ss_x, ss_y);
        let max_rect = MAX_TXSIZE_RECT_LOOKUP
            .get(plane_bsize)
            .copied()
            .unwrap_or_else(|| {
                panic!(
                    "max_uv_txsize: luma bsize {bsize} has no valid chroma plane size at \
                 subsampling ({ss_x},{ss_y}) — a corrupt-frame condition the caller must \
                 reject before reconstruction"
                )
            });
        adjusted_tx_size(max_rect)
    }

    /// `scale_chroma_bsize` (reconintra.c): the block size the chroma availability
    /// logic (`has_top_right`/`has_bottom_left`) sees — sub-8x8 dimensions on a
    /// subsampled axis are promoted to the shared-chroma group's size.
    pub fn scale_chroma_bsize(bsize: usize, ss_x: usize, ss_y: usize) -> usize {
        const BLOCK_4X4: usize = 0;
        const BLOCK_4X8: usize = 1;
        const BLOCK_8X4: usize = 2;
        const BLOCK_8X16: usize = 4;
        const BLOCK_16X8: usize = 5;
        const BLOCK_4X16: usize = 16;
        const BLOCK_16X4: usize = 17;
        match bsize {
            BLOCK_4X4 => match (ss_x, ss_y) {
                (1, 1) => BLOCK_8X8,
                (1, 0) => BLOCK_8X4,
                (0, 1) => BLOCK_4X8,
                _ => bsize,
            },
            BLOCK_4X8 => match (ss_x, ss_y) {
                (1, _) => BLOCK_8X8,
                _ => bsize,
            },
            BLOCK_8X4 => match (ss_x, ss_y) {
                (_, 1) => BLOCK_8X8,
                _ => bsize,
            },
            BLOCK_4X16 => match (ss_x, ss_y) {
                (1, _) => BLOCK_8X16,
                _ => bsize,
            },
            BLOCK_16X4 => match (ss_x, ss_y) {
                (_, 1) => BLOCK_16X8,
                _ => bsize,
            },
            _ => bsize,
        }
    }

    /// `_intra_mode_to_tx_type[INTRA_MODES]` (blockd.h): the transform type an intra
    /// prediction mode implies for chroma (UV transform types are not coded).
    const INTRA_MODE_TO_TX_TYPE: [usize; 13] = [0, 1, 2, 0, 3, 1, 2, 2, 1, 3, 1, 2, 3];

    /// `av1_get_tx_type` (blockd.h), intra UV: the mode-implied type, demoted to
    /// DCT_DCT when the block's ext-tx set does not carry it.
    pub fn uv_tx_type(uv_mode: i32, uv_tx_size: usize, reduced_tx_set: bool) -> usize {
        let t = INTRA_MODE_TO_TX_TYPE[get_uv_mode(uv_mode as usize) as usize];
        if ext_tx_derive(uv_tx_size, false, reduced_tx_set, t, false, 0, 0).used == 1 {
            t
        } else {
            0
        }
    }

    /// `ROUND_POWER_OF_TWO`.
    #[inline]
    pub(super) fn round_power_of_two(value: i32, n: usize) -> i32 {
        (value + ((1 << n) >> 1)) >> n
    }

    /// `max_block_wide` / `max_block_high` (blockd.h) for an arbitrary plane: the
    /// plane block's in-frame extent in the plane's 4px units — the plane block
    /// size reduced by the (negative, luma-eighth-pel) frame-edge distance scaled
    /// by the plane subsampling.
    pub fn max_block_units_ss(plane_px: i32, mb_to_edge: i32, ss: usize) -> usize {
        let px = if mb_to_edge < 0 {
            plane_px + (mb_to_edge >> (3 + ss))
        } else {
            plane_px
        };
        (px >> 2) as usize
    }

    // ---- configuration -------------------------------------------------------------

    /// Frame/tile-level configuration for the KEY-frame luma decode driver. The tile
    /// is the whole frame (tile origin 0,0; tile ends = frame ends). See the crate
    /// docs for the gates that are fixed off in this cut.
    #[derive(Clone, Debug)]
    pub struct KfTileConfig {
        /// Frame height/width in 4x4 mode-info units (whole-mi frame sizes only).
        pub mi_rows: i32,
        /// Frame width in 4x4 mode-info units.
        pub mi_cols: i32,
        /// Bit depth (8/10/12); pixels are u16 at every depth.
        pub bd: i32,
        /// `seq_params->monochrome`: when true no UV symbols exist and the luma
        /// reconstruction is the complete frame. When false the U/V planes are
        /// fully reconstructed (mode-info symbols, chroma coefficients, intra +
        /// CfL prediction) at the configured subsampling.
        pub monochrome: bool,
        /// `seq_params->subsampling_x` / `subsampling_y` (only meaningful when
        /// `!monochrome`): (0,0) = 4:4:4, (1,0) = 4:2:2, (1,1) = 4:2:0. A
        /// subsampled axis requires an even mi count (the C `set_mb_mi` aligns
        /// frame mi dimensions to 8 pixels, so shared-chroma groups never straddle
        /// the frame edge).
        pub subsampling_x: usize,
        /// Vertical chroma subsampling (see [`Self::subsampling_x`]).
        pub subsampling_y: usize,
        /// `seq_params->color_config.matrix_coefficients` (CICP). Needed for
        /// film-grain synthesis (`AOM_CICP_MC_IDENTITY` (0) selects the luma legal
        /// range for chroma under `clip_to_restricted_range`) and carried through
        /// to [`frame::FrameDecode`] for the caller's color pipeline.
        pub matrix_coefficients: i32,
        /// `seq_params->color_config.color_primaries` (CICP). Display metadata
        /// only — no effect on reconstruction; carried to `FrameDecode`.
        pub color_primaries: i32,
        /// `seq_params->color_config.transfer_characteristics` (CICP). Display
        /// metadata only; carried to `FrameDecode`.
        pub transfer_characteristics: i32,
        /// `seq_params->color_config.color_range` (true = full range). Display
        /// metadata only; carried to `FrameDecode`.
        pub full_range: bool,
        /// `seq_params->color_config.chroma_sample_position`
        /// (`AOM_CSP_UNKNOWN`/`_VERTICAL`/`_COLOCATED`). Display metadata only;
        /// carried to `FrameDecode`.
        pub chroma_sample_position: i32,
        /// `cdef_info.cdef_bits` (0..=3): per-64x64 CDEF strength literal width.
        pub cdef_bits: u32,
        /// `!seq_params->enable_intra_edge_filter`.
        pub disable_edge_filter: bool,
        /// `seq_params->enable_filter_intra` (the bsize/mode gates are per block).
        pub enable_filter_intra: bool,
        /// `features.tx_mode`: `TX_MODE_LARGEST` (no tx-size bits) or
        /// `TX_MODE_SELECT` (per-block tx-size depth symbols). `ONLY_4X4` requires
        /// `coded_lossless`, which is out of scope.
        pub tx_mode: TxMode,
        /// `features.reduced_tx_set_used`.
        pub reduced_tx_set: bool,
        /// `quant_params.base_qindex` (the frame base; a block's effective
        /// qindex is `av1_get_qindex(seg, segment_id, base_or_carry)`). Also the
        /// tx-type signalling gate: `av1_read_tx_type` codes tx types only when
        /// `xd->qindex[segment_id]` — the per-segment FRAME-level qindex, not
        /// the delta-q-modified carry — is non-zero. `base_qindex == 0` with all
        /// plane deltas zero would be `coded_lossless` in C (a different decode
        /// path, out of scope): give a zero-base config a non-zero plane delta.
        pub base_qindex: i32,
        /// `quant_params.y_dc_delta_q` / `u_dc_delta_q` / `u_ac_delta_q` /
        /// `v_dc_delta_q` / `v_ac_delta_q` (read_quantization; each in
        /// `[-63, 63]`). Y's AC has no delta — `base_qindex` is the Y AC point.
        pub y_dc_delta_q: i32,
        /// U-plane DC quantizer delta (`[-63, 63]`).
        pub u_dc_delta_q: i32,
        /// U-plane AC quantizer delta (`[-63, 63]`).
        pub u_ac_delta_q: i32,
        /// V-plane DC quantizer delta (`[-63, 63]`).
        pub v_dc_delta_q: i32,
        /// V-plane AC quantizer delta (`[-63, 63]`).
        pub v_ac_delta_q: i32,
        /// `delta_q_info.delta_q_present_flag` (requires `base_qindex > 0`, as
        /// the C frame header only codes it then) + `delta_q_res` (1/2/4/8).
        pub delta_q_present: bool,
        /// `delta_q_res`: the per-superblock qindex delta step (1/2/4/8).
        pub delta_q_res: i32,
        /// `delta_q_info.delta_lf_present_flag` / `delta_lf_multi` /
        /// `delta_lf_res` (1/2/4/8). Only codable when `delta_q_present` (the C
        /// frame header nests it there). Decoded and carried per block; no
        /// reconstruction effect INSIDE the tile decoder (which returns the
        /// pre-filter reconstruction, like C's). `frame.rs`'s deblock stage does
        /// read the per-block `delta_lf_from_base` / `delta_lf[]` carries when it
        /// filters the frame — see the crate-doc delta-LF bullet.
        pub delta_lf_present: bool,
        /// `delta_lf_multi`: separate loop-filter deltas per component.
        pub delta_lf_multi: bool,
        /// `delta_lf_res`: the per-block loop-filter delta step (1/2/4/8).
        pub delta_lf_res: i32,
        /// Loop-restoration frame geometry (`cm->rst_info` slice): per-plane
        /// frame restoration type + unit size + the frame crop dims that size
        /// the unit grid. Default (all `RESTORE_NONE`) codes no RU params —
        /// the pre-restoration tile syntax is unchanged.
        pub lr: aom_dsp::entropy::lr::LrFrameConfig,
        /// `cm->seg` — the frame's segmentation state (`read_segmentation`, the
        /// KEY-frame form: when enabled, `update_map`/`update_data` are forced on
        /// and `temporal_update` off). When enabled, per-block segment ids are
        /// coded in the tile (the spatial-pred symbol / spatial prediction on
        /// skip), `SEG_LVL_ALT_Q` shifts each block's dequant qindex
        /// (`av1_get_qindex`), and `SEG_LVL_SKIP` forces the block skip flag.
        /// No segment may be LOSSLESS (effective qindex 0 with all plane deltas
        /// zero — `xd->lossless[i]`): that switches the C per-block transform
        /// path (forced TX_4X4 + WHT), which is out of scope (asserted).
        pub seg: Segmentation,
        /// `seq_params->sb_size == BLOCK_128X128` (`use_128x128_superblock` from
        /// the sequence header): `false` = 64x64 superblocks (`mib_size` = 16 mi
        /// per side, partition tree roots at [`BLOCK_64X64`]); `true` = 128x128
        /// (`mib_size` = 32, roots at [`BLOCK_128X128`]). Drives the tile SB
        /// walk step, the partition-tree root bsize, the per-SB left-context
        /// reset stride, [`aom_dsp::entropy::partition::read_cdef`]'s
        /// `cdef_transmitted[4]` unit indexing (already generic on `sb_size`),
        /// and the loop-restoration corners-in-sb SB extent
        /// ([`aom_dsp::entropy::lr::lr_corners_in_sb`]'s `mi_size_wide`/`mi_size_high`
        /// args). CDEF's own 64x64 filter-block granularity and restoration's
        /// RU (unit) size are independent of this flag (spec-fixed / a separate
        /// config axis, respectively).
        pub sb_size_128: bool,
        /// `features.allow_screen_content_tools` (frame header): gates PALETTE mode
        /// per-block (`av1_allow_palette`, `allow_palette` — also needs the
        /// block's own bsize <= 64x64). Intra block copy (`allow_intrabc`) is the
        /// OTHER screen-content tool this flag enables in C.
        pub allow_screen_content_tools: bool,
        /// `p.allow_intrabc` (frame header): intra block copy. Monochrome intrabc
        /// KEY frames are in the envelope; colour intrabc is still rejected upstream
        /// in `frame.rs` pending chroma reconstruction. Drives
        /// [`KfBlockState::allow_intrabc`].
        pub allow_intrabc: bool,
        /// `quant_params.using_qmatrix` (`read_quantization`): the frame codes
        /// per-position inverse-QM weights into each 2-D-transform block's dequant
        /// (`av1_get_iqmatrix` / [`crate::qm`]). When false every block takes the
        /// flat dequant (the pre-QM behaviour), so a non-QM frame is unaffected.
        pub using_qmatrix: bool,
        /// `quant_params.qmatrix_level_y` / `_u` / `_v` (`QM_LEVEL_BITS` = 4 each,
        /// `0..=15`): the per-plane QM level selecting the `iwt_matrix_ref` set.
        /// Only meaningful when `using_qmatrix`; level 15 is the flat matrix.
        pub qm_y: usize,
        /// U-plane QM level (see [`Self::qm_y`]).
        pub qm_u: usize,
        /// V-plane QM level (see [`Self::qm_y`]).
        pub qm_v: usize,
        /// `features.disable_cdf_update` (frame header uncompressed bit; the encoder
        /// sets it under `cdf_update_mode == 0`, and it is forced on by
        /// `error_resilient_mode` for reference frames). When true the tile symbol
        /// reader does NOT adapt CDFs: every `read_symbol` leaves its CDF at the
        /// loaded/initial value for the whole tile. Threaded to the reader as
        /// `dec.allow_update_cdf = !disable_cdf_update`
        /// (`av1/decoder/decodeframe.c`: `allow_update_cdf = !large_scale &&
        /// !disable_cdf_update`). The single-tile KEY frame is never `large_scale`,
        /// so the reader's flag is exactly `!disable_cdf_update`.
        pub disable_cdf_update: bool,
    }

    /// `av1_calculate_segdata` (av1/common/seg_common.c) — the derived
    /// segmentation facts: `segid_preskip` (any active feature `>=
    /// SEG_LVL_REF_FRAME` — the id must be read before the skip flag) and
    /// `last_active_segid` (the highest segment with any active feature, the
    /// segment-id alphabet bound).
    pub fn calculate_segdata(seg: &Segmentation) -> (bool, i32) {
        /// `SEG_LVL_REF_FRAME` (seg_common.h).
        const SEG_LVL_REF_FRAME: usize = 5;
        let mut segid_preskip = false;
        let mut last_active_segid = 0i32;
        for i in 0..MAX_SEGMENTS {
            for j in 0..SEG_LVL_MAX {
                if seg.feature_mask[i] & (1 << j) != 0 {
                    segid_preskip |= j >= SEG_LVL_REF_FRAME;
                    last_active_segid = i as i32;
                }
            }
        }
        (segid_preskip, last_active_segid)
    }

    /// The per-plane `[dc, ac]` dequant steps for an effective qindex — the shared
    /// formula of `setup_segmentation_dequant` (frame level, decodeframe.c) and
    /// the per-block delta-q recompute in `parse_decode_block`: per plane the
    /// frame's dc/ac deltas fold in via `av1_{dc,ac}_quant_QTX` (which clamp
    /// `qindex + delta` to `[0, MAXQ]`); Y's AC delta is always 0. `qindex` is the
    /// block's EFFECTIVE index — `av1_get_qindex(seg, segment_id, base_or_carry)`,
    /// i.e. one row of the C's per-segment `seg_dequant_QTX` table (the identity
    /// row without `SEG_LVL_ALT_Q`).
    pub fn plane_dequants(cfg: &KfTileConfig, qindex: i32) -> [[i16; 2]; 3] {
        let bd = cfg.bd as u8;
        [
            [
                av1_dc_quant_qtx(qindex, cfg.y_dc_delta_q, bd),
                av1_ac_quant_qtx(qindex, 0, bd),
            ],
            [
                av1_dc_quant_qtx(qindex, cfg.u_dc_delta_q, bd),
                av1_ac_quant_qtx(qindex, cfg.u_ac_delta_q, bd),
            ],
            [
                av1_dc_quant_qtx(qindex, cfg.v_dc_delta_q, bd),
                av1_ac_quant_qtx(qindex, cfg.v_ac_delta_q, bd),
            ],
        ]
    }

    /// The per-plane QM levels for a segment — `setup_segmentation_dequant`'s
    /// `qmlevel_{y,u,v}` (`decodeframe.c`). `av1_use_qmatrix` is
    /// `using_qmatrix && !xd->lossless[segment_id]`; when it holds each plane uses
    /// its frame-level `qmatrix_level_*`, otherwise the flat top level
    /// (`NUM_QM_LEVELS - 1`). `xd->lossless[i]` is the segment's FRAME-level
    /// effective qindex (`av1_get_qindex` on `base_qindex`, not the delta-q carry)
    /// being 0 with all plane dc/ac deltas zero — the same condition
    /// `is_coded_lossless` sums over. Feeds [`crate::qm::iqmatrix`] per block.
    pub(super) fn frame_qm_levels(cfg: &KfTileConfig, segment_id: usize) -> [usize; 3] {
        let flat = qm::NUM_QM_LEVELS - 1;
        if !cfg.using_qmatrix {
            return [flat; 3];
        }
        let seg_qindex = av1_get_qindex(&cfg.seg, segment_id, cfg.base_qindex);
        let seg_lossless = seg_qindex == 0
            && cfg.y_dc_delta_q == 0
            && cfg.u_dc_delta_q == 0
            && cfg.u_ac_delta_q == 0
            && cfg.v_dc_delta_q == 0
            && cfg.v_ac_delta_q == 0;
        if seg_lossless {
            [flat; 3]
        } else {
            [cfg.qm_y, cfg.qm_u, cfg.qm_v]
        }
    }

    // The tile's CDF state is libaom's FRAME_CONTEXT itself —
    // [`aom_dsp::entropy::partition::KfFrameContext`] (the KEY-frame-intra slice at C
    // dims). The driver selects every symbol's instance from its per-context
    // arrays; the coefficient arena (`KfFrameContext::coeff`) must be sized
    // `aom_dsp::txb::CDF_ARENA_LEN`.

    // ---- decode result --------------------------------------------------------------

    /// One decoded leaf block: its position/size, the partition type that created it,
    /// the decoded mode info, and the per-txb `(eob, tx_type)` in raster order
    /// (plane 0; skip blocks record `(0, 0)` per txb). `txbs_uv` holds the chroma
    /// txbs (plane 1's in raster order, then plane 2's) for chroma-reference
    /// blocks — empty for monochrome / non-chroma-reference blocks.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct DecodedBlockKf {
        /// Block row in 4x4 mode-info units.
        pub mi_row: i32,
        /// Block column in 4x4 mode-info units.
        pub mi_col: i32,
        /// `BlockSize` discriminant of the leaf.
        pub bsize: usize,
        /// The `PARTITION_*` value that produced this leaf.
        pub partition: usize,
        /// The decoded mode info.
        pub info: MbModeInfoKf,
        /// Luma transform size (`TxSize` discriminant).
        pub tx_size: usize,
        /// Luma txbs as `(tx_type, eob)` in raster order; a skip block records `(0, 0)` per txb.
        pub txbs: Vec<(usize, usize)>,
        /// Chroma txbs (plane 1's in raster order, then plane 2's); empty for monochrome or non-chroma-reference blocks.
        pub txbs_uv: Vec<(usize, usize)>,
        /// Loop-filter mode-info the INTER path carries out-of-band (the intra
        /// `info` fields don't describe an inter block): `Some((ref_frame[0], mode))`
        /// for an inter block, `None` for intra/intrabc. C's `av1_loop_filter_frame`
        /// reads `ref_frame[0]`, `is_inter_block`, and `mode_lf_lut[mode]` per block
        /// to pick the per-block filter level (`ref_deltas`/`mode_deltas`) and the
        /// `skip_txfm && is_inter` boundary-skip decision; for an inter block those
        /// come from here, for intra/intrabc from `info` (ref0 = INTRA_FRAME,
        /// is_inter = `use_intrabc`, mode = `y_mode`).
        pub inter_lf: Option<(i32, i32)>,
    }

    /// A decoded KEY-frame tile: the reconstruction planes (superblock-aligned;
    /// the frame crop is `width x height` luma pixels / `width_uv x height_uv`
    /// chroma pixels at the top-left), the pre-order partition sequence (every
    /// visited node, including uncoded forced partitions), and the per-leaf decode
    /// records. The chroma planes are empty for monochrome.
    #[derive(Clone, Debug)]
    pub struct KfTileDecode {
        /// Luma reconstruction: `u8` samples at bd8, `u16` at bd10/12 — see
        /// [`ReconPlane`]. [`ReconPlane::to_u16`] widens bit-exactly for `u16`
        /// consumers.
        pub recon: ReconPlane,
        /// Luma row stride in samples.
        pub stride: usize,
        /// Visible (crop) luma width in samples.
        pub width: usize,
        /// Visible (crop) luma height in samples.
        pub height: usize,
        /// U-plane reconstruction (empty when monochrome).
        pub recon_u: ReconPlane,
        /// V-plane reconstruction (empty when monochrome).
        pub recon_v: ReconPlane,
        /// Chroma row stride in samples.
        pub stride_uv: usize,
        /// Visible (crop) chroma width in samples.
        pub width_uv: usize,
        /// Visible (crop) chroma height in samples.
        pub height_uv: usize,
        /// Pre-order partition sequence: one `PARTITION_*` discriminant per visited node, including forced (uncoded) partitions.
        pub tree: Vec<i8>,
        /// Per-leaf decode records in decode order.
        pub blocks: Vec<DecodedBlockKf>,
        /// Per-plane restoration-unit parameters in unit-grid raster order
        /// (`rst_info[plane].unit_info`), decoded interleaved with the SB walk
        /// (`loop_restoration_read_sb_coeffs`); empty when the plane's frame
        /// restoration type is `RESTORE_NONE`.
        pub lr_units: [Vec<aom_dsp::entropy::lr::LrUnitInfo>; 3],
        /// `Some(reason)` when the tile walk hit a corrupt-frame / out-of-envelope
        /// condition on untrusted input (see [`TileKf::corrupt`]). The
        /// `Result`-returning tile-payload entry points in `frame.rs` translate
        /// this into an `Err` and discard the partial reconstruction; `None` on
        /// every conformant in-envelope decode.
        pub corrupt: Option<String>,
        /// `Some(name)` when the tile walk hit a CONFORMANT-but-unsupported tool
        /// (see [`TileKf::unsupported`]): a well-formed stream using a feature
        /// outside this build's decode envelope — e.g. an `experimental-video`
        /// family with the feature off. Same unwind + discarded reconstruction as
        /// `corrupt`, but surfaces as `DecodeError::UnsupportedFeature`, never
        /// `Malformed` — a valid stream must not be reported corrupt.
        pub unsupported: Option<&'static str>,
        /// `Some(reason)` when the tile walk was cancelled via the caller's stop
        /// token (polled per SB row / per tile). The `Result`-returning entry
        /// points translate this into `DecodeError::Cancelled`; `None` when there
        /// was no token or it never fired.
        pub cancelled: Option<StopReason>,
        /// The frame's END-OF-FRAME saved entropy context (the
        /// `context_update_tile_id` tile's adapted CDFs — `REFRESH_FRAME_CONTEXT_
        /// BACKWARD`), set by `decode_frame_tiles_kf` / `decode_frame_tiles_inter`.
        /// Consumed as the base context of a later frame naming this one as its
        /// `primary_ref_frame`. `None` only if the update tile never decoded.
        pub saved_ctx: Option<Box<FrameContexts>>,
        /// The per-8x8 frame MV grid this frame stores (C `cur_frame->mvs`), for
        /// later frames' temporal motion-field projection. Stride
        /// `(mi_cols + 1) >> 1`, all-`NONE` on a KEY frame.
        pub frame_mvs: Vec<MvRefCell>,
    }

    /// A stored reference frame for inter prediction: the FILTERED reconstruction
    /// (post deblock/CDEF/superres/loop-restoration, PRE film-grain) at the coded
    /// (post-superres upscaled) resolution, superblock-aligned strides matching the
    /// producing `KfTileDecode`. `build_inter_predictor` (aom-inter) reads these
    /// planes and edge-replicates OOB reads, so no explicit border is needed. The
    /// walking-skeleton target (`av1-1-b8-01-size-64x64` frame 1) references only
    /// frame 0's `RefFrame`.
    #[derive(Clone, Debug)]
    pub struct RefFrame {
        /// Luma samples, `u16` at every bit depth.
        pub y: Vec<u16>,
        /// U-plane samples, `u16` at every bit depth (empty when monochrome).
        pub u: Vec<u16>,
        /// V-plane samples, `u16` at every bit depth (empty when monochrome).
        pub v: Vec<u16>,
        /// Luma row stride in samples.
        pub stride: usize,
        /// Chroma row stride in samples.
        pub stride_uv: usize,
        /// Plane VISIBLE (crop) dimensions for MC edge replication — the reference's
        /// `y_crop_width/height` / `uv_crop_width/height`, i.e. the values C's
        /// `av1_setup_pre_planes` loads into `pre_buf->width/height` (from
        /// `src->crop_widths/crop_heights`) and `build_mc_border` clamps against.
        /// These are the frame's coded (post-superres-upscale) VISIBLE dims, NOT the
        /// SB/mi-aligned recon extent: on a partial-edge frame (dims not a multiple of
        /// 8px) the mi-aligned recon is TALLER/WIDER than the crop, and a bottom/right
        /// edge block's interp taps must edge-replicate at the CROP boundary — reading
        /// the invisible mi-aligned recon rows past it diverges from C.
        pub width: usize,
        /// Visible (crop) luma height in samples.
        pub height: usize,
        /// Visible (crop) chroma width in samples.
        pub width_uv: usize,
        /// Visible (crop) chroma height in samples.
        pub height_uv: usize,
        /// This frame's `order_hint`.
        pub order_hint: i32,
    }

    impl RefFrame {
        /// Capture the filtered reconstruction from a post-filtered `KfTileDecode`
        /// (call after [`crate::frame::run_post_filters`], before crop/film-grain).
        /// `crop_*` are the frame's VISIBLE dimensions (`y_crop_width/height` and
        /// `uv_crop_width/height`), which drive the MC border clamp — see the field
        /// docs on [`RefFrame`]. The recon buffers + strides stay SB/mi-aligned.
        pub fn from_filtered(
            t: &KfTileDecode,
            order_hint: i32,
            crop_w: usize,
            crop_h: usize,
            crop_w_uv: usize,
            crop_h_uv: usize,
        ) -> Self {
            RefFrame {
                // Phase A: the reference planes stay `u16`; a bd8 (`LowBd`) recon
                // widens bit-exactly here. The lowbd Phase B may narrow these.
                y: t.recon.to_u16(),
                u: t.recon_u.to_u16(),
                v: t.recon_v.to_u16(),
                stride: t.stride,
                stride_uv: t.stride_uv,
                width: crop_w,
                height: crop_h,
                width_uv: crop_w_uv,
                height_uv: crop_h_uv,
                order_hint,
            }
        }
    }

    /// The inter-frame-level state the inter mode-info driver + motion compensation
    /// need beyond the shared [`KfTileConfig`]: the single reference frame and the
    /// header flags that gate the per-block reads. The walking-skeleton envelope
    /// (single LAST reference, `SINGLE_REFERENCE` mode, `primary_ref = NONE`,
    /// `tx_mode = LARGEST`, no segmentation / skip-mode / delta-q).
    #[derive(Clone, Copy)]
    pub struct InterFrameCfg<'r> {
        /// The bound reference frames, indexed `LAST(1)..ALTREF(7)` minus 1 — the
        /// per-frame `ref_frame_idx` mapping already resolved to stored frames.
        /// `None` for a ref type whose slot is unavailable (a conformant stream
        /// never codes a block referencing one).
        pub refs: [Option<&'r RefFrame>; 7],
        /// `cm->ref_frame_sign_bias[ref]` (`av1_setup_frame_sign_bias`): 1 when
        /// the ref's order hint is AFTER the current frame. Indexed by
        /// `MV_REFERENCE_FRAME` (0 unused).
        pub ref_frame_sign_bias: [i8; 8],
        /// `cm->ref_frame_side[ref]` (`av1_calculate_ref_frame_side`): 1 when the
        /// ref is a future frame, feeding `av1_copy_frame_mvs`' store rule.
        /// Indexed by `MV_REFERENCE_FRAME` (0 unused).
        pub ref_frame_side: [i8; 8],
        /// The frame's temporal motion field (`cm->tpl_mvs`, 8x8 cells, built by
        /// `av1_setup_motion_field`), `None` when `allow_ref_frame_mvs` is off or
        /// order hints are disabled (the per-block scan then models the empty
        /// field). Read by the temporal arm of `find_inter_mv_refs`.
        pub tpl_cells: Option<&'r [aom_dsp::entropy::dv_ref::TplMvRef]>,
        /// Tpl-grid stride: `(mi_cols + 1) >> 1`.
        pub tpl_stride: usize,
        /// `get_relative_dist(cur_order_hint, ref_order_hint[rf])` per
        /// `MV_REFERENCE_FRAME` — `add_tpl_ref_mv`'s projection numerator.
        pub tpl_cur_offset: [i32; 8],
        /// `allow_high_precision_mv`: motion vectors carry 1/8-pel precision.
        pub allow_high_precision_mv: bool,
        /// `cur_frame_force_integer_mv`: motion vectors are forced to integer pel.
        pub cur_frame_force_integer_mv: bool,
        /// Frame-level `interp_filter` (`4 == SWITCHABLE`).
        pub interp_filter: i32,
        /// `is_motion_mode_switchable`: the per-block motion mode is signalled.
        pub switchable_motion_mode: bool,
        /// `allow_ref_frame_mvs`: temporal motion-vector projection is enabled.
        pub allow_ref_frame_mvs: bool,
        /// `reference_select`: single vs compound reference is signalled per block.
        pub reference_mode_select: bool,
        /// `seq_header.enable_dual_filter`: separate x/y interpolation filters may be signalled.
        pub enable_dual_filter: bool,
        /// `allow_warped_motion`: WARPED_CAUSAL is a permitted motion mode.
        pub allow_warped_motion: bool,
        /// The frame's `skip_mode_flag` ("skip mode present"): gates the
        /// per-block `skip_mode` symbol read.
        pub skip_mode_present: bool,
        /// `seq_header.enable_interintra_compound`: gates the inter-intra flag read
        /// on an interintra-allowed inter block.
        pub enable_interintra_compound: bool,
        /// `seq_header.enable_masked_compound`: with `is_comp_ref_allowed`, gates
        /// the `comp_group_idx` read (masked-compound group selector).
        pub enable_masked_compound: bool,
        /// `seq_header.order_hint_info.enable_dist_wtd_comp`: gates the
        /// `compound_idx` read (dist-wtd vs plain-average selector) in group 0.
        pub enable_dist_wtd_comp: bool,
        /// `seq_header.enable_order_hint`: order hints active (comp-index ctx +
        /// dist-wtd weight distances are 0 without them).
        pub enable_order_hint: bool,
        /// `seq_header.order_hint_info.order_hint_bits_minus_1` — wraps
        /// `get_relative_dist` for the compound contexts/weights.
        pub order_hint_bits_minus_1: i32,
        /// The bound refs' order hints (`get_ref_frame_buf(cm, ref)->order_hint`),
        /// indexed by `MV_REFERENCE_FRAME` (0 for an unbound slot, matching C's
        /// NULL-buf arm) — feeds `get_comp_index_context` and
        /// `dist_wtd_comp_weight_assign`.
        pub ref_order_hints: [i32; 8],
        /// Per-reference global-motion `wmtype` (`global_motion[ref].wmtype`;
        /// `0 = IDENTITY`). The inter MV scan (`find_inter_mv_refs`) currently assumes
        /// IDENTITY global motion (the base MV for a NEWMV/GLOBALMV block with an empty
        /// ref-mv list); a non-identity ref is guarded (a later chunk — every target
        /// through 16x18 is identity-GM).
        pub gm_wmtype: [u8; 7],
        /// `xd->block_ref_scale_factors[ref]` (`av1_setup_scale_factors_for_frame`)
        /// — per-bound-ref LUMA scale factors, indexed `LAST(1)..ALTREF(7)` minus 1
        /// like `refs` (identity where the slot is unbound). Computed in
        /// `decode_inter_tile_payload` once the parsed frame dims are known; an
        /// out-of-spec ratio stays `is_valid() == false`, which the payload decoder
        /// turns into a `Malformed` before any block reads it
        /// (`setup_frame_size_with_refs`'s `has_valid_ref_frame` check).
        pub ref_sf: [aom_dsp::inter::scale::ScaleFactors; 7],
        /// This frame's `order_hint`.
        pub order_hint: i32,
    }

    /// The inter mode-info CDFs, loaded from the `default_cdfs` tables (the
    /// `primary_ref = NONE` default-context load) and threaded across a tile's inter
    /// blocks so they ADAPT (`update_cdf`) exactly like [`KfFrameContext`] does for
    /// intra: hosted on [`TileKf::inter_cdfs`], reset to defaults per tile in
    /// [`TileKf::start_tile`], read+adapted in place by every inter symbol read.
    /// `Copy` so [`TileKf::decode_block_inter`] can take a local snapshot, adapt it
    /// through the reads (the `single_ref` sub-tree is assembled into a scratch by
    /// [`InterCdfs::ref_frame_cdfs`] and its adaptations copied back), then persist.
    #[derive(Clone, Copy)]
    pub(crate) struct InterCdfs {
        pub(super) intra_inter: [[u16; 3]; 4],
        /// `comp_inter_cdf[COMP_INTER_CONTEXTS]` (CDF_SIZE(2)): the single-vs-
        /// compound reference flag, read for every comp-allowed (min-dim >= 8)
        /// block of a `REFERENCE_MODE_SELECT` frame
        /// ([`aom_dsp::entropy::partition::reference_mode_context`]).
        pub(super) comp_inter: [[u16; 3]; 5],
        /// `comp_ref_type_cdf[COMPREF_CONTEXTS]` (CDF_SIZE(2)): the uni-vs-bidir
        /// compound-reference-type flag (read_compound_ref's first symbol).
        pub(super) comp_ref_type: [[u16; 3]; 5],
        /// `uni_comp_ref_cdf[UNI_COMP_REF_CONTEXTS][3]` (CDF_SIZE(2)): the three
        /// bits of the unidirectional-pair tree (`{BWDREF,ALTREF}` vs the
        /// LAST/LAST2|LAST3|GOLDEN sub-trees).
        pub(super) uni_comp_ref: [[[u16; 3]; 3]; 3],
        /// `comp_ref_cdf[REF_CONTEXTS][FWD_REFS-1]` (CDF_SIZE(2)): the bidir
        /// pair's forward-ref bits (LAST/LAST2/LAST3/GOLDEN tree).
        pub(super) comp_ref: [[[u16; 3]; 3]; 3],
        /// `comp_bwdref_cdf[REF_CONTEXTS][BWD_REFS-1]` (CDF_SIZE(2)): the bidir
        /// pair's backward-ref bits (BWDREF/ALTREF2/ALTREF tree).
        pub(super) comp_bwdref: [[[u16; 3]; 2]; 3],
        /// `inter_compound_mode_cdf[MODE_CTX_REF_FRAMES]` (CDF_SIZE(
        /// INTER_COMPOUND_MODES=8)): the compound sub-mode, read on the
        /// `av1_mode_context_analyzer` context.
        pub(super) inter_compound_mode: [[u16; 9]; 8],
        /// `compound_index_cdf[COMP_INDEX_CONTEXTS]` (CDF_SIZE(2)): the
        /// distance-weighted-vs-average selector inside compound group 0.
        pub(super) compound_idx: [[u16; 3]; 6],
        /// `comp_group_idx_cdf[COMP_GROUP_IDX_CONTEXTS]` (CDF_SIZE(2)): the
        /// average-group vs masked-group selector (masked_compound_used only).
        pub(super) comp_group_idx: [[u16; 3]; 6],
        /// `compound_type_cdf[BLOCK_SIZES_ALL]` (CDF_SIZE(MASKED_COMPOUND_TYPES=2)):
        /// wedge-vs-diffwtd inside the masked group (consumed by the step-4b masked
        /// predictor).
        pub(super) compound_type: [[u16; 3]; 22],
        pub(super) single_ref: [[[u16; 3]; 6]; 3],
        pub(super) newmv: [[u16; 3]; 6],
        pub(super) zeromv: [[u16; 3]; 2],
        pub(super) refmv: [[u16; 3]; 6],
        pub(super) drl: [[u16; 3]; 3],
        pub(super) switchable_interp: [[u16; 4]; 16],
        pub(super) nmv_joints: [u16; 5],
        pub(super) nmv_comps: [[u16; 69]; 2],
        /// `obmc_cdf[BLOCK_SIZES_ALL]` (CDF_SIZE(2)): the 2-symbol OBMC-vs-SIMPLE
        /// flag read when the motion-mode ceiling is `OBMC_CAUSAL`.
        pub(super) obmc: [[u16; 3]; 22],
        /// `motion_mode_cdf[BLOCK_SIZES_ALL]` (CDF_SIZE(MOTION_MODES=3)): the
        /// 3-symbol SIMPLE/OBMC/WARP mode read when the ceiling is `WARPED_CAUSAL`.
        pub(super) motion_mode: [[u16; 4]; 22],
        /// `interintra_cdf[BLOCK_SIZE_GROUPS]` (CDF_SIZE(2)): the inter-intra flag.
        pub(super) interintra: [[u16; 3]; 4],
        /// `interintra_mode_cdf[BLOCK_SIZE_GROUPS]` (CDF_SIZE(INTERINTRA_MODES=4)):
        /// the inter-intra mode, read when the flag is set (decodemv.c:1391).
        pub(super) interintra_mode: [[u16; 5]; 4],
        /// `wedge_interintra_cdf[BLOCK_SIZES_ALL]` (CDF_SIZE(2)): wedge-vs-smooth,
        /// read when `av1_is_wedge_used(bsize)` (decodemv.c:1398).
        pub(super) wedge_interintra: [[u16; 3]; 22],
        /// `wedge_idx_cdf[BLOCK_SIZES_ALL]` (CDF_SIZE(MAX_WEDGE_TYPES=16)): the
        /// wedge shape (decodemv.c:1402). Shared with inter-inter COMPOUND_WEDGE.
        pub(super) wedge_idx: [[u16; 17]; 22],
        /// `y_mode_cdf[BLOCK_SIZE_GROUPS]` (CDF_SIZE(INTRA_MODES=13)): the Y mode of
        /// an INTRA block inside this inter frame (`read_intra_block_mode_info`,
        /// decodemv.c:1077) — the size-group table, NOT the KEY frame's
        /// neighbour-context `kf_y_cdf`. Lives here rather than on [`KfFrameContext`]
        /// because the KEY-frame path never codes it.
        pub(super) y_mode: [[u16; 14]; 4],
    }

    impl InterCdfs {
        pub(super) fn defaults() -> Self {
            use aom_dsp::entropy::default_cdfs as d;
            InterCdfs {
                intra_inter: d::DEFAULT_INTRA_INTER,
                comp_inter: d::DEFAULT_COMP_INTER,
                comp_ref_type: d::DEFAULT_COMP_REF_TYPE,
                uni_comp_ref: d::DEFAULT_UNI_COMP_REF,
                comp_ref: d::DEFAULT_COMP_REF,
                comp_bwdref: d::DEFAULT_COMP_BWDREF,
                inter_compound_mode: d::DEFAULT_INTER_COMPOUND_MODE,
                compound_idx: d::DEFAULT_COMPOUND_IDX,
                comp_group_idx: d::DEFAULT_COMP_GROUP_IDX,
                compound_type: d::DEFAULT_COMPOUND_TYPE,
                single_ref: d::DEFAULT_SINGLE_REF,
                newmv: d::DEFAULT_NEWMV,
                zeromv: d::DEFAULT_ZEROMV,
                refmv: d::DEFAULT_REFMV,
                drl: d::DEFAULT_DRL,
                switchable_interp: d::DEFAULT_SWITCHABLE_INTERP,
                nmv_joints: d::DEFAULT_NMV_JOINTS,
                nmv_comps: d::DEFAULT_NMV_COMPS,
                obmc: d::DEFAULT_OBMC,
                motion_mode: d::DEFAULT_MOTION_MODE,
                interintra: d::DEFAULT_INTERINTRA,
                interintra_mode: d::DEFAULT_INTERINTRA_MODE,
                wedge_interintra: d::DEFAULT_WEDGE_INTERINTRA,
                wedge_idx: d::DEFAULT_WEDGE_IDX,
                y_mode: d::DEFAULT_Y_MODE,
            }
        }

        /// The compound-side ref-frame CDF contexts [`Self::ref_frame_cdfs`]
        /// resolved for the block's neighbours — returned so the post-read
        /// copy-back writes each adapted row to the slot it came from.
        /// `crt` is `av1_get_comp_reference_type_context` (edge-neighbour
        /// driven); the rest are the `neighbors_ref_counts` votings shared with
        /// the single-ref contexts (`pred_common.c`).
        pub(super) fn compound_ref_ctxs(
            rc: &[u8; 8],
            crt: usize,
        ) -> (usize, [usize; 3], [usize; 3], [usize; 2]) {
            use aom_dsp::entropy::partition as p;
            (
                crt,
                [
                    // uni_comp_ref_cdf ctxs: p = fwd-vs-bwd counts (=
                    // single_ref_p1), p1 = LAST2 vs LAST3|GOLDEN, p2 = LAST3 vs
                    // GOLDEN (av1_get_pred_context_uni_comp_ref_{p,p1,p2}).
                    p::single_ref_p1_context(rc) as usize,
                    p::pred_ctx_last2_or_l3gld(rc) as usize,
                    p::pred_ctx_last3_or_gld(rc) as usize,
                ],
                [
                    // comp_ref_cdf ctxs: p = (L+L2) vs (L3+G), p1 = L vs L2,
                    // p2 = L3 vs G (av1_get_pred_context_comp_ref_{p,p1,p2}).
                    p::pred_ctx_ll2_or_l3gld(rc) as usize,
                    p::pred_ctx_last_or_last2(rc) as usize,
                    p::pred_ctx_last3_or_gld(rc) as usize,
                ],
                [
                    // comp_bwdref_cdf ctxs: p = (B+A2) vs A, p1 = B vs A2
                    // (av1_get_pred_context_comp_bwdref_{p,p1}).
                    p::pred_ctx_brfarf2_or_arf(rc) as usize,
                    p::pred_ctx_brf_or_arf2(rc) as usize,
                ],
            )
        }

        /// Assemble the 16-entry ref-frame CDF array `read_ref_frames` indexes —
        /// the single-reference sub-tree slots `[10..16]` AND the compound slots
        /// `[1..10]` (comp_ref_type / uni_comp_ref / comp_ref / comp_bwdref), each
        /// at its pred context from the neighbour ref counts (`rc`) and the
        /// edge-neighbour compound-ref-type context (`crt_ctx`). Slot `[0]`
        /// (`comp_inter`) is filled by the caller. Returns the assembled array plus
        /// the compound contexts for the adapted-row copy-back.
        pub(super) fn ref_frame_cdfs(
            &self,
            rc: &[u8; 8],
            crt_ctx: usize,
        ) -> ([[u16; 3]; 16], (usize, [usize; 3], [usize; 3], [usize; 2])) {
            use aom_dsp::entropy::partition as p;
            let ctxs = Self::compound_ref_ctxs(rc, crt_ctx);
            let mut cdfs = [[0u16; 3]; 16];
            cdfs[1] = self.comp_ref_type[ctxs.0];
            cdfs[2] = self.uni_comp_ref[ctxs.1[0]][0];
            cdfs[3] = self.uni_comp_ref[ctxs.1[1]][1];
            cdfs[4] = self.uni_comp_ref[ctxs.1[2]][2];
            cdfs[5] = self.comp_ref[ctxs.2[0]][0];
            cdfs[6] = self.comp_ref[ctxs.2[1]][1];
            cdfs[7] = self.comp_ref[ctxs.2[2]][2];
            cdfs[8] = self.comp_bwdref[ctxs.3[0]][0];
            cdfs[9] = self.comp_bwdref[ctxs.3[1]][1];
            cdfs[10] = self.single_ref[p::single_ref_p1_context(rc) as usize][0];
            cdfs[11] = self.single_ref[p::pred_ctx_brfarf2_or_arf(rc) as usize][1];
            cdfs[12] = self.single_ref[p::pred_ctx_ll2_or_l3gld(rc) as usize][2];
            cdfs[13] = self.single_ref[p::pred_ctx_last_or_last2(rc) as usize][3];
            cdfs[14] = self.single_ref[p::pred_ctx_last3_or_gld(rc) as usize][4];
            cdfs[15] = self.single_ref[p::pred_ctx_brf_or_arf2(rc) as usize][5];
            (cdfs, ctxs)
        }
    }

    /// The complete adaptive entropy context of a frame — C's `FRAME_CONTEXT`, as
    /// the port splits it: the shared KEY/intra + coefficient + var-tx contexts
    /// ([`KfFrameContext`], whose `txfm_partition` field carries the tile-local
    /// var-tx CDF on save) and the inter mode-info contexts (`InterCdfs`).
    ///
    /// Life cycle (multi-frame decode): a frame's base context is either the
    /// defaults for its `base_qindex` (`primary_ref_frame == PRIMARY_REF_NONE`,
    /// `setup_past_independence`) or the SAVED context of the reference slot its
    /// `primary_ref_frame` names (forward CDF inheritance). Each tile starts from
    /// a fresh copy of the base (`tile_data->tctx = *cm->fc`) and adapts
    /// independently; at end of frame the `context_update_tile_id` tile's adapted
    /// context becomes this frame's saved context (`REFRESH_FRAME_CONTEXT_BACKWARD`,
    /// decodeframe.c:5489) unless `disable_frame_end_update_cdf`, in which case the
    /// BASE context is saved unchanged.
    #[derive(Clone)]
    pub struct FrameContexts {
        pub(crate) kf: aom_dsp::entropy::partition::KfFrameContext,
        pub(crate) inter: InterCdfs,
    }

    impl FrameContexts {
        /// The default context for a `primary_ref = NONE` frame at `base_qindex`
        /// (`av1_setup_past_independence` + `av1_default_coef_probs`).
        pub fn defaults(base_qindex: i32) -> Self {
            FrameContexts {
                kf: aom_dsp::entropy::partition::KfFrameContext::default_for_qindex(base_qindex),
                inter: InterCdfs::defaults(),
            }
        }

        /// `av1_reset_cdf_symbol_counters` (entropy.c:85, called at the
        /// end-of-frame context save, decodeframe.c:5492): zero every CDF row's
        /// adaptation-counter slot so a frame inheriting this context via
        /// `primary_ref_frame` restarts the update-rate ramp exactly as C does.
        /// Without this the carried counters slow later frames' adaptation and
        /// the chain drifts off the reference within a few frames.
        pub fn reset_cdf_counters(&mut self) {
            self.kf.reset_cdf_counters();
            let ic = &mut self.inter;
            #[inline]
            fn r1<const L: usize>(row: &mut [u16; L], nsymbs: usize) {
                row[nsymbs] = 0;
            }
            for a in ic.intra_inter.iter_mut() {
                r1(a, 2);
            }
            for a in ic.comp_inter.iter_mut() {
                r1(a, 2);
            }
            for a in ic.single_ref.iter_mut().flatten() {
                r1(a, 2);
            }
            // The compound-ref tables (comp_ref_type / uni_comp_ref / comp_ref /
            // comp_bwdref) — `RESET_CDF_COUNTER` at entropy.c:124-127 — and the
            // compound block-type rows (inter_compound_mode / compound_idx /
            // comp_group_idx / compound_type — :103, :129-130). Same reset as the
            // single-ref tables; without it a `primary_ref_frame` inheritance would
            // carry stale adaptation counters into the next frame's compound reads.
            for a in ic.comp_ref_type.iter_mut() {
                r1(a, 2);
            }
            for a in ic.uni_comp_ref.iter_mut().flatten() {
                r1(a, 2);
            }
            for a in ic.comp_ref.iter_mut().flatten() {
                r1(a, 2);
            }
            for a in ic.comp_bwdref.iter_mut().flatten() {
                r1(a, 2);
            }
            for a in ic.inter_compound_mode.iter_mut() {
                r1(a, 8); // INTER_COMPOUND_MODES
            }
            for a in ic.compound_idx.iter_mut() {
                r1(a, 2);
            }
            for a in ic.comp_group_idx.iter_mut() {
                r1(a, 2);
            }
            for a in ic.compound_type.iter_mut() {
                r1(a, 2); // MASKED_COMPOUND_TYPES
            }
            for a in ic.newmv.iter_mut() {
                r1(a, 2);
            }
            for a in ic.zeromv.iter_mut() {
                r1(a, 2);
            }
            for a in ic.refmv.iter_mut() {
                r1(a, 2);
            }
            for a in ic.drl.iter_mut() {
                r1(a, 2);
            }
            for a in ic.switchable_interp.iter_mut() {
                r1(a, 3); // SWITCHABLE_FILTERS
            }
            r1(&mut ic.nmv_joints, 4);
            for c in ic.nmv_comps.iter_mut() {
                aom_dsp::entropy::partition::reset_nmv_comp_counters(c);
            }
            for a in ic.obmc.iter_mut() {
                r1(a, 2);
            }
            for a in ic.motion_mode.iter_mut() {
                r1(a, 3); // MOTION_MODES
            }
            for a in ic.interintra.iter_mut() {
                r1(a, 2);
            }
            for a in ic.interintra_mode.iter_mut() {
                r1(a, 4); // INTERINTRA_MODES
            }
            for a in ic.wedge_interintra.iter_mut() {
                r1(a, 2);
            }
            for a in ic.wedge_idx.iter_mut() {
                r1(a, 16);
            }
            for a in ic.y_mode.iter_mut() {
                r1(a, 13); // INTRA_MODES
            }
        }
    }

    impl std::fmt::Debug for FrameContexts {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("FrameContexts { .. }")
        }
    }

    /// Cached `AOM_DBG_BLOCKS` env flag: per-block decode tracing (block position,
    /// mode facts, arithmetic-decoder `tell_frac`) for differential debugging
    /// against the instrumented libaom accounting dump. One env lookup total.
    pub(crate) fn dbg_blocks() -> bool {
        aom_dsp::trace_on!(aom_dsp::trace::Trace::DbgBlocks)
    }

    /// One 8x8 cell of a reference frame's stored motion grid.
    pub use aom_dsp::entropy::motion_field::MvRefCell;

    /// One tile's mi-space extent within the frame (`TileInfo::mi_row_start` /
    /// `mi_row_end` / `mi_col_start` / `mi_col_end`, `av1_tile_set_row` /
    /// `av1_tile_set_col`, tile_common.c: `row_start_sb[row] << mib_size_log2`,
    /// clamped to the frame's `mi_rows`/`mi_cols`). Drives tile-relative
    /// `up_available`/`left_available` (`mi_row/col > mi_row/col_start` — NOT
    /// `> 0`: a block at a tile's own top/left edge has no available neighbour
    /// even when the tile itself sits interior to the frame) and
    /// [`aom_dsp::entropy::partition::intra_avail`]'s `tile_col_end`/`tile_row_end`
    /// (has_top_right/has_bottom_left must not reach across a tile boundary).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TileBoundsKf {
        /// First mode-info row of the tile (inclusive).
        pub mi_row_start: i32,
        /// One past the last mode-info row of the tile.
        pub mi_row_end: i32,
        /// First mode-info column of the tile (inclusive).
        pub mi_col_start: i32,
        /// One past the last mode-info column of the tile.
        pub mi_col_end: i32,
    }

    impl TileBoundsKf {
        /// The single-tile envelope: one tile spanning the whole frame — what
        /// [`decode_tile_kf`] always uses.
        pub(super) fn whole_frame(cfg: &KfTileConfig) -> Self {
            TileBoundsKf {
                mi_row_start: 0,
                mi_row_end: cfg.mi_rows,
                mi_col_start: 0,
                mi_col_end: cfg.mi_cols,
            }
        }
    }

    /// One tile's entropy-coded byte payload + mi-space bounds, in raster
    /// `(tile_row, tile_col)` order — the input to [`decode_frame_tiles_kf`].
    #[derive(Clone, Copy, Debug)]
    pub struct TileBytesKf<'a> {
        /// The tile's coded bytes (tile data, after the tile-size field).
        pub bytes: &'a [u8],
        /// The tile's mode-info bounds.
        pub bounds: TileBoundsKf,
    }

    // ---- shared driver helpers (also used by the roundtrip mirror encoder) ----------

    /// `max_block_wide` / `max_block_high` (av1/common/blockd.h), luma: the block's
    /// in-frame extent in 4x4 units — full size, reduced by the (negative)
    /// eighth-pel distance past the frame edge.
    pub fn max_block_units(full_px: i32, mb_to_edge: i32) -> usize {
        let px = if mb_to_edge < 0 {
            full_px + (mb_to_edge >> 3)
        } else {
            full_px
        };
        (px >> 2) as usize
    }

    /// `av1_read_tx_type`'s intra CDF selection:
    /// `intra_ext_tx_cdf[eset][square_tx_size][intra_dir]` out of the frame
    /// context's per-eset arrays ([`KfFrameContext::ext_tx_1ddct`] /
    /// [`KfFrameContext::ext_tx_dtt4`], passed as disjoint borrows so the caller
    /// keeps the coefficient arena). The intra direction is
    /// `fimode_to_intradir[filter_intra_mode]` for a filter-intra block, else the
    /// Y mode. DCT-only sets (eset 0) never code a symbol — any slot satisfies the
    /// unused argument.
    pub fn intra_ext_tx_cdf<'a>(
        ext_tx_1ddct: &'a mut [[[u16; 8]; 13]; 4],
        ext_tx_dtt4: &'a mut [[[u16; 6]; 13]; 4],
        tx_size: usize,
        reduced_tx_set: bool,
        use_filter_intra: bool,
        filter_intra_mode: usize,
        y_mode: usize,
    ) -> &'a mut [u16] {
        let d = ext_tx_derive(
            tx_size,
            false,
            reduced_tx_set,
            0,
            use_filter_intra,
            filter_intra_mode,
            y_mode,
        );
        match d.eset {
            1 => &mut ext_tx_1ddct[d.square as usize][d.intra_dir as usize],
            2 => &mut ext_tx_dtt4[d.square as usize][d.intra_dir as usize],
            _ => &mut ext_tx_dtt4[0][0], // DCT-only set: never coded
        }
    }

    /// `av1_read_tx_type`'s INTER CDF selection for an intra-block-copy block:
    /// `inter_ext_tx_cdf[eset][square_tx_size]` out of the frame context's padded
    /// `[EXT_TX_SETS_INTER][EXT_TX_SIZES][CDF_SIZE(TX_TYPES)]` table. Intrabc is
    /// `is_inter_block`, so `ext_tx_derive(is_inter = true)` picks the inter set; the
    /// intra-direction / filter-intra arguments are unused on the inter path.
    /// eset 0 (DCT-only) codes nothing — any slot satisfies the unused argument.
    pub fn inter_ext_tx_cdf(
        inter_ext_tx: &mut [[[u16; 17]; 4]; 4],
        tx_size: usize,
        reduced_tx_set: bool,
    ) -> &mut [u16] {
        let d = ext_tx_derive(tx_size, true, reduced_tx_set, 0, false, 0, 0);
        let (eset, square) = (d.eset as usize, d.square as usize);
        // `square == EXT_TX_SIZES` (TX_64X64 -> TXSIZE_SQR == 4) selects the DCT-only
        // set, which codes NO tx_type symbol (num == 1) — but a malformed inter block
        // can reach here with such a tx_size and must not index the [4][4] table OOB.
        // Return any in-bounds slot (it is never actually read on the DCT-only path);
        // mirrors the intra path's `ext_tx_dtt4[0][0]` DCT-only fallback above.
        // Byte-inert on conformant streams (their coded ext-tx tx sizes are 0..=3).
        if eset >= 4 || square >= 4 {
            return &mut inter_ext_tx[0][0];
        }
        &mut inter_ext_tx[eset][square]
    }
} // mod tile_internals

// ---- the driver -----------------------------------------------------------------

/// A [`DvGrid`] view over the decode driver's per-mi block-vector grid
/// (`TileKf::mi_dv`), addressed by offset from the current block's
/// `(mi_row, mi_col)`. `av1_find_mv_refs`'s own tile-bounds `is_inside` gate
/// filters candidates, so out-of-frame offsets return a non-contributing
/// default cell.
struct MiDvGrid<'a> {
    mi_dv: &'a [DvNbrPacked],
    cols: i32,
    rows: i32,
    mi_row: i32,
    mi_col: i32,
}

impl DvGrid for MiDvGrid<'_> {
    fn get(&self, row_offset: i32, col_offset: i32) -> DvNbr {
        let r = self.mi_row + row_offset;
        let c = self.mi_col + col_offset;
        if r >= 0 && r < self.rows && c >= 0 && c < self.cols {
            DvNbr::from_packed(self.mi_dv[(r * self.cols + c) as usize])
        } else {
            DvNbr::default()
        }
    }
}

/// `TXFM_PARTITION_CONTEXTS` = `(TX_SIZES - TX_8X8) * 6 - 3` = 21 (`enums.h`):
/// the number of var-tx split-flag CDF contexts.
const TXFM_PARTITION_CONTEXTS: usize = 21;

/// `default_txfm_partition_cdf` (`av1/common/entropymode.c`): the fixed default
/// var-tx split-flag CDF — one `AOM_CDF2(x)` per context, stored as
/// `[32768 - x, 0, 0]` (matching every other 2-symbol default, e.g.
/// `DEFAULT_INTRABC`). Copied verbatim into the frame context at setup (NOT
/// qindex-selected), then adapted per read.
///
/// FORK NOTE: this CDF logically belongs inside
/// [`aom_dsp::entropy::partition::KfFrameContext`] alongside every other frame CDF,
/// but that struct is outside this fork's edit scope, so the decoder hosts it on
/// [`TileKf`] as per-tile state (reset in [`TileKf::start_tile`] like the
/// per-tile `KfFrameContext`). For a KEY frame this is byte-identical — the
/// context always loads from this fixed default and there is no cross-frame CDF
/// carry (`primary_ref_frame == PRIMARY_REF_NONE`). Relocate into
/// `KfFrameContext` when integrating.
const DEFAULT_TXFM_PARTITION_CDF: [[u16; 3]; TXFM_PARTITION_CONTEXTS] = [
    [4187, 0, 0],
    [8922, 0, 0],
    [11921, 0, 0],
    [8453, 0, 0],
    [14572, 0, 0],
    [20635, 0, 0],
    [13977, 0, 0],
    [21881, 0, 0],
    [21763, 0, 0],
    [5589, 0, 0],
    [12764, 0, 0],
    [21487, 0, 0],
    [6219, 0, 0],
    [13460, 0, 0],
    [18544, 0, 0],
    [4753, 0, 0],
    [11222, 0, 0],
    [18368, 0, 0],
    [4603, 0, 0],
    [10367, 0, 0],
    [16680, 0, 0],
];

/// `sub_tx_size_map[TX_SIZES_ALL]` (`common_data.h`): one var-tx quadtree split step.
const SUB_TX_SIZE_MAP: [usize; 19] = [0, 0, 1, 2, 3, 0, 0, 1, 1, 2, 2, 3, 3, 5, 6, 7, 8, 9, 10];
/// `MAX_VARTX_DEPTH` (`enums.h`).
const VARTX_MAX_DEPTH: i32 = 2;
/// `TX_4X4` transform-size index — the var-tx recursion's terminal size.
const TX_4X4_IDX: usize = 0;

/// `max_block_wide` (`av1_common_int.h`) for luma (plane 0, subsampling 0): the
/// block's transform-unit width, clipped to the frame's right edge via the
/// 1/8-pel `mb_to_right_edge`.
fn max_block_wide_luma(bsize: usize, mb_to_right_edge: i32) -> i32 {
    let mut w = BLOCK_SIZE_WIDE[bsize];
    if mb_to_right_edge < 0 {
        w += mb_to_right_edge >> 3; // 3 + subsampling_x(=0)
    }
    w >> 2 // MI_SIZE_LOG2
}

/// `max_block_high` (`av1_common_int.h`) for luma (plane 0, subsampling 0).
fn max_block_high_luma(bsize: usize, mb_to_bottom_edge: i32) -> i32 {
    let mut h = BLOCK_SIZE_HIGH[bsize];
    if mb_to_bottom_edge < 0 {
        h += mb_to_bottom_edge >> 3; // 3 + subsampling_y(=0)
    }
    h >> 2 // MI_SIZE_LOG2
}

/// Record a var-tx leaf tx size for the uniformity guard: the first leaf sets
/// the reference size; any later leaf of a different size flags the partition
/// non-uniform (see [`read_tx_size_vartx`]).
/// At a var-tx leaf: (a) track uniformity via `first_leaf`/`non_uniform`, and
/// (b) stamp the leaf's tx size over its mi footprint in `leaf_grid` (per-4x4,
/// block-relative, `grid_stride` = block width in mi units, `grid_h` = height).
/// The reconstruction walk ([`collect_vartx_leaves`]) reads this grid at a
/// node's top-left cell to decide split-vs-leaf, exactly as C's
/// `decode_reconstruct_tx` reads `mbmi->inter_tx_size[]`. Footprint clamped to
/// the grid extent (edge blocks).
#[allow(clippy::too_many_arguments)]
fn vartx_leaf(
    first_leaf: &mut i32,
    non_uniform: &mut bool,
    leaf_grid: &mut [u8],
    grid_stride: usize,
    grid_h: usize,
    blk_row: i32,
    blk_col: i32,
    leaf: usize,
) {
    if *first_leaf < 0 {
        *first_leaf = leaf as i32;
    } else if *first_leaf != leaf as i32 {
        *non_uniform = true;
    }
    let (br, bc) = (blk_row as usize, blk_col as usize);
    let lh = TX_SIZE_HIGH_UNIT[leaf].min(grid_h - br);
    let lw = TX_SIZE_WIDE_UNIT[leaf].min(grid_stride - bc);
    for r in 0..lh {
        for c in 0..lw {
            leaf_grid[(br + r) * grid_stride + bc + c] = leaf as u8;
        }
    }
}

/// `read_tx_size_vartx` (`av1/decoder/decodeframe.c`): the recursive
/// variable-transform-size split READER for an inter / intrabc block, the exact
/// inverse of the encoder's [`aom_dsp::entropy::partition::write_tx_size_vartx`]. At
/// each quadtree node it reads a split flag from `txfm_partition_cdf[ctx]` (2
/// symbols), stamps the neighbour txfm-context arrays via
/// [`txfm_partition_update`], and recurses into the `sub_tx_size_map` children
/// down to `MAX_VARTX_DEPTH`. `tx_size_out` receives C's `mbmi->tx_size` — set at
/// exactly the leaves where C sets it (an out-of-bounds child leaves the running
/// value untouched, matching C's early `return`).
///
/// This is the SIZE-READ phase (C's `read_block_tx_size`): it fills `leaf_grid`
/// with the per-4x4 leaf tx sizes (C's `mbmi->inter_tx_size[]`) so the later
/// reconstruction phase ([`collect_vartx_leaves`]) can walk the same quadtree.
/// `non_uniform` records whether the leaves differ; the caller uses it to pick
/// the uniform fast loop vs the general leaf-walk.
#[allow(clippy::too_many_arguments)]
fn read_tx_size_vartx(
    dec: &mut OdEcDec,
    txfm_partition_cdf: &mut [[u16; 3]; TXFM_PARTITION_CONTEXTS],
    above_ctx: &mut [u8],
    left_ctx: &mut [u8],
    bsize: usize,
    mb_to_right_edge: i32,
    mb_to_bottom_edge: i32,
    tx_size: usize,
    depth: i32,
    blk_row: i32,
    blk_col: i32,
    tx_size_out: &mut usize,
    first_leaf: &mut i32,
    non_uniform: &mut bool,
    leaf_grid: &mut [u8],
    grid_stride: usize,
    grid_h: usize,
) {
    let max_blocks_high = max_block_high_luma(bsize, mb_to_bottom_edge);
    let max_blocks_wide = max_block_wide_luma(bsize, mb_to_right_edge);
    if blk_row >= max_blocks_high || blk_col >= max_blocks_wide {
        return;
    }
    let (bc, br) = (blk_col as usize, blk_row as usize);
    if depth == VARTX_MAX_DEPTH {
        *tx_size_out = tx_size;
        vartx_leaf(
            first_leaf,
            non_uniform,
            leaf_grid,
            grid_stride,
            grid_h,
            blk_row,
            blk_col,
            tx_size,
        );
        txfm_partition_update(&mut above_ctx[bc..], &mut left_ctx[br..], tx_size, tx_size);
        return;
    }

    let ctx = txfm_partition_context(above_ctx[bc], left_ctx[br], bsize, tx_size);
    let is_split = read_symbol(dec, &mut txfm_partition_cdf[ctx], 2);
    if is_split != 0 {
        let sub_txs = SUB_TX_SIZE_MAP[tx_size];
        if sub_txs == TX_4X4_IDX {
            *tx_size_out = sub_txs;
            vartx_leaf(
                first_leaf,
                non_uniform,
                leaf_grid,
                grid_stride,
                grid_h,
                blk_row,
                blk_col,
                sub_txs,
            );
            txfm_partition_update(&mut above_ctx[bc..], &mut left_ctx[br..], sub_txs, tx_size);
            return;
        }
        let bsw = TX_SIZE_WIDE_UNIT[sub_txs] as i32;
        let bsh = TX_SIZE_HIGH_UNIT[sub_txs] as i32;
        let mut row = 0;
        while row < TX_SIZE_HIGH_UNIT[tx_size] as i32 {
            let mut col = 0;
            while col < TX_SIZE_WIDE_UNIT[tx_size] as i32 {
                read_tx_size_vartx(
                    dec,
                    txfm_partition_cdf,
                    above_ctx,
                    left_ctx,
                    bsize,
                    mb_to_right_edge,
                    mb_to_bottom_edge,
                    sub_txs,
                    depth + 1,
                    blk_row + row,
                    blk_col + col,
                    tx_size_out,
                    first_leaf,
                    non_uniform,
                    leaf_grid,
                    grid_stride,
                    grid_h,
                );
                col += bsw;
            }
            row += bsh;
        }
    } else {
        *tx_size_out = tx_size;
        vartx_leaf(
            first_leaf,
            non_uniform,
            leaf_grid,
            grid_stride,
            grid_h,
            blk_row,
            blk_col,
            tx_size,
        );
        txfm_partition_update(&mut above_ctx[bc..], &mut left_ctx[br..], tx_size, tx_size);
    }
}

/// Reconstruction-phase walk (C's `decode_reconstruct_tx`, luma): re-derive the
/// var-tx quadtree from the per-4x4 `leaf_grid` produced by the size-read phase
/// and emit the leaf `(blk_row, blk_col, tx_size)` triples in DFS quadrant order
/// (TL, TR, BL, BR) — the order the coefficient stream expects. A node is a leaf
/// iff its size equals the stored leaf size at its top-left cell; no bitstream is
/// read here. `max_blocks_*` clamp edge blocks.
#[allow(clippy::too_many_arguments)]
fn collect_vartx_leaves(
    leaf_grid: &[u8],
    grid_stride: usize,
    blk_row: usize,
    blk_col: usize,
    tx_size: usize,
    max_blocks_high: usize,
    max_blocks_wide: usize,
    out: &mut Vec<(usize, usize, usize)>,
) {
    if blk_row >= max_blocks_high || blk_col >= max_blocks_wide {
        return;
    }
    let plane_tx = leaf_grid[blk_row * grid_stride + blk_col] as usize;
    if tx_size == plane_tx {
        out.push((blk_row, blk_col, tx_size));
        return;
    }
    let sub_txs = SUB_TX_SIZE_MAP[tx_size];
    let bsw = TX_SIZE_WIDE_UNIT[sub_txs];
    let bsh = TX_SIZE_HIGH_UNIT[sub_txs];
    let row_end = TX_SIZE_HIGH_UNIT[tx_size].min(max_blocks_high - blk_row);
    let col_end = TX_SIZE_WIDE_UNIT[tx_size].min(max_blocks_wide - blk_col);
    let mut row = 0;
    while row < row_end {
        let mut col = 0;
        while col < col_end {
            collect_vartx_leaves(
                leaf_grid,
                grid_stride,
                blk_row + row,
                blk_col + col,
                sub_txs,
                max_blocks_high,
                max_blocks_wide,
                out,
            );
            col += bsw;
        }
        row += bsh;
    }
}

/// Intra-block-copy chroma prediction: copy a `w x h` block from `src_plane`
/// at the DV-derived integer position `src_off`, applying the 2-tap intrabc
/// bilinear filter when the (subsampled) chroma DV lands at half-pel. libaom's
/// `av1_intrabc_bilinear_filter` is `{128,0}` at full-pel and `{64,64}` at
/// half-pel; across all four subpel cases the `av1_highbd_convolve_*_sr_intrabc`
/// kernels reduce to these closed forms, bit-identical at every bit depth (the
/// FILTER_BITS=7 rounding collapses to a simple average). `subpel_x`/`subpel_y`
/// are each 0 (full) or 8 (half); the half-pel axes read one extra column/row,
/// which DV validity guarantees is already reconstructed.
#[allow(clippy::too_many_arguments)]
fn intrabc_chroma_predict(
    src_plane: &[u16],
    src_off: usize,
    stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    w: usize,
    h: usize,
    subpel_x: i32,
    subpel_y: i32,
    bd: i32,
) {
    let max = (1i32 << bd) - 1;
    let clip = |v: i32| v.clamp(0, max) as u16;
    match (subpel_x != 0, subpel_y != 0) {
        (false, false) => {
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                dst[d..d + w].copy_from_slice(&src_plane[s..s + w]);
            }
        }
        (true, false) => {
            // horizontal half-pel: (a + b + 1) >> 1
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                for c in 0..w {
                    let a = src_plane[s + c] as i32;
                    let b = src_plane[s + c + 1] as i32;
                    dst[d + c] = clip((a + b + 1) >> 1);
                }
            }
        }
        (false, true) => {
            // vertical half-pel: (a + b + 1) >> 1
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                for c in 0..w {
                    let a = src_plane[s + c] as i32;
                    let b = src_plane[s + c + stride] as i32;
                    dst[d + c] = clip((a + b + 1) >> 1);
                }
            }
        }
        (true, true) => {
            // both half-pel: (a00 + a01 + a10 + a11 + 2) >> 2
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                for c in 0..w {
                    let a00 = src_plane[s + c] as i32;
                    let a01 = src_plane[s + c + 1] as i32;
                    let a10 = src_plane[s + c + stride] as i32;
                    let a11 = src_plane[s + c + stride + 1] as i32;
                    dst[d + c] = clip((a00 + a01 + a10 + a11 + 2) >> 2);
                }
            }
        }
    }
}

/// bd8 lowbd twin of [`intrabc_chroma_predict`]: identical closed forms on
/// `u8` samples. Byte-identical at bd8 — the 2-tap averages of `0..=255`
/// inputs stay `<= 255` before the (now-vacuous) clamp, exactly the values the
/// u16 kernel clamps to `(1 << 8) - 1`.
#[allow(clippy::too_many_arguments)]
fn intrabc_chroma_predict_u8(
    src_plane: &[u8],
    src_off: usize,
    stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    w: usize,
    h: usize,
    subpel_x: i32,
    subpel_y: i32,
) {
    let clip = |v: i32| v.clamp(0, 255) as u8;
    match (subpel_x != 0, subpel_y != 0) {
        (false, false) => {
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                dst[d..d + w].copy_from_slice(&src_plane[s..s + w]);
            }
        }
        (true, false) => {
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                for c in 0..w {
                    let a = src_plane[s + c] as i32;
                    let b = src_plane[s + c + 1] as i32;
                    dst[d + c] = clip((a + b + 1) >> 1);
                }
            }
        }
        (false, true) => {
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                for c in 0..w {
                    let a = src_plane[s + c] as i32;
                    let b = src_plane[s + c + stride] as i32;
                    dst[d + c] = clip((a + b + 1) >> 1);
                }
            }
        }
        (true, true) => {
            for r in 0..h {
                let s = src_off + r * stride;
                let d = r * dst_stride;
                for c in 0..w {
                    let a00 = src_plane[s + c] as i32;
                    let a01 = src_plane[s + c + 1] as i32;
                    let a10 = src_plane[s + c + stride] as i32;
                    let a11 = src_plane[s + c + stride + 1] as i32;
                    dst[d + c] = clip((a00 + a01 + a10 + a11 + 2) >> 2);
                }
            }
        }
    }
}

struct TileKf<'c> {
    cfg: &'c KfTileConfig,
    /// Luma reconstruction plane, SB-aligned, `stride` = aligned width in px.
    /// `u8` samples at bd8, `u16` at bd10/12 ([`ReconPlane`]).
    recon: ReconPlane,
    stride: usize,
    /// Chroma reconstruction planes (`stride_uv = stride >> ss_x`); empty when
    /// monochrome.
    recon_u: ReconPlane,
    recon_v: ReconPlane,
    stride_uv: usize,
    /// Phase A lowbd-delegation scratch: the widened `u16` copy of the plane
    /// rectangle a highbd kernel runs on when the plane is `LowBd`
    /// ([`ReconPlane::with_wide_rect`]). Unused (never grown) on highbd planes.
    wide_rect: Vec<u16>,
    /// Phase A lowbd-delegation scratch for the intra-prediction neighbour
    /// apron ([`with_wide_apron`]).
    wide_apron: Vec<u16>,
    /// Per-plane coefficient entropy contexts (`xd->above_entropy_context[plane]`
    /// / `xd->left_entropy_context[plane]`): above spans the aligned tile width
    /// (one i8 per mi col, zeroed once per tile; chroma planes index it at
    /// `adjusted_mi_col >> ss_x`); left is the one-SB-tall rolling column,
    /// zeroed at each SB row, indexed by `(mi_row & 31) >> ss_y`.
    above_e: [Vec<i8>; 3],
    left_e: [[i8; 32]; 3],
    /// Partition contexts with the same lifetimes/indexing.
    above_p: Vec<i8>,
    left_p: [i8; 32],
    /// Txfm contexts (`above_txfm_context` / `left_txfm_context_buffer`): one
    /// byte per mi holding the neighbouring transform's pixel width (above) /
    /// height (left), reset to [`TXFM_CTX_INIT`] (=64) per tile / per SB row
    /// and stamped by `set_txfm_ctxs` after every block's tx size resolves.
    /// Feeds `get_tx_size_context` under `TX_MODE_SELECT`.
    above_t: Vec<u8>,
    left_t: [u8; 32],
    /// Var-tx split-flag CDF (`txfm_partition_cdf[TXFM_PARTITION_CONTEXTS]`),
    /// read by intrabc (is_inter) blocks that signal their transform size via
    /// [`read_tx_size_vartx`]. Hosted here rather than in the shared
    /// [`KfFrameContext`] (see [`DEFAULT_TXFM_PARTITION_CDF`]); reset to the
    /// fixed default per tile in [`TileKf::start_tile`], adapts within a tile.
    txfm_partition: [[u16; 3]; TXFM_PARTITION_CONTEXTS],
    /// Per-mi mode-info grid (frame-cropped stamps, like the C mi grid): the
    /// [`MiNbrKf`] projection (`y_mode` + `skip_txfm`) every context selection
    /// reads through `xd->above_mbmi` / `xd->left_mbmi`, and which also feeds
    /// `get_filt_type` (edge-filter type 1 when a neighbour's y mode is
    /// SMOOTH/SMOOTH_V/SMOOTH_H).
    mi: Vec<MiNbrKf>,
    /// Per-mi block-vector grid: the intrabc projection of `xd->mi[]` that
    /// `av1_find_mv_refs(INTRA_FRAME)` scans (`use_intrabc`, own `bsize`, and the
    /// block's DV `mv[0]`), kept parallel to `mi` rather than fattening the
    /// encode-shared [`MiNbrKf`]. Frame-cropped stamps (like `mi`); every cell
    /// is a non-intrabc DC default until an intrabc block stamps its DV. Also
    /// carries the neighbour `is_inter_block`/`bsize` `get_tx_size_context` reads.
    mi_dv: Vec<DvNbrPacked>,
    /// Per-mi coded interpolation-filter grid `(y_filter, x_filter)` — the
    /// neighbour projection of `MB_MODE_INFO::interp_filters` that
    /// `av1_get_pred_context_switchable_interp` (pred_common.c) reads through
    /// `xd->mi[-1]` / `xd->mi[-mi_stride]` when selecting the switchable-interp
    /// CDF context. Kept parallel to `mi_dv` (which supplies the neighbour's
    /// `ref_frame[0/1]` — `get_ref_filter_type` only returns the stored filter
    /// when the neighbour references the current block's ref). Frame-cropped
    /// stamps like `mi_dv`; every cell is `(0, 0)` = `EIGHTTAP_REGULAR` (C's mi
    /// grid init) until an inter block stamps its resolved filters. Only inter
    /// frames read it (KEY frames never reach the switchable-interp path), so
    /// ordinary KEY decodes never index it.
    mi_interp: Vec<(u8, u8)>,
    /// The per-8x8 frame MV grid this frame STORES for later frames' temporal
    /// motion-field projection (C `cur_frame->mvs`, one [`MvRefCell`] per 8x8,
    /// stride `ROUND_POWER_OF_TWO(mi_cols, 1)`). Filled by
    /// [`Self::stamp_frame_mvs`] on the inter path; stays all-`NONE` on a KEY
    /// frame (`intra_copy_frame_mvs` stores `NONE` everywhere).
    frame_mvs: Vec<MvRefCell>,
    /// The frame's BASE entropy context for the inter mode-info CDFs: the
    /// defaults (`primary_ref = NONE`) or the primary reference's saved
    /// context. `start_tile` reloads [`Self::inter_cdfs`] from this per tile
    /// (`tile_data->tctx = *cm->fc`).
    base_inter_cdfs: InterCdfs,
    /// Same for the var-tx partition CDF (the tile-local authoritative copy of
    /// `KfFrameContext::txfm_partition`).
    base_txfm_partition: [[u16; 3]; TXFM_PARTITION_CONTEXTS],
    /// Per-mi luma transform-type grid (`cm->tx_type_map`, mi granularity): the
    /// luma tx-type each 4x4 unit resolved to, stamped over every luma txb's mi
    /// footprint. Read only by colour intrabc chroma reconstruction, where the
    /// chroma tx-type is the CO-LOCATED luma tx-type (`av1_get_tx_type`,
    /// `is_inter_block` chroma branch) rather than a UV-mode-derived one — the
    /// co-location can reach a sibling block in a shared sub-8x8 chroma group,
    /// so this must be tile-wide, not per-block. Empty (never indexed) unless
    /// the frame is colour AND allows intrabc, so ordinary frames pay nothing.
    luma_tt: Vec<u8>,
    /// Per-mi UV-mode grid (same frame-cropped stamps): what the chroma
    /// `get_filt_type` reads through `xd->chroma_above_mbmi` /
    /// `xd->chroma_left_mbmi` (`is_smooth(mbmi, plane > 0)` checks the
    /// neighbour's uv_mode). Non-chroma-reference blocks stamp `UV_DC_PRED`
    /// (the C `read_intra_frame_mode_info` else-branch), but the chroma
    /// neighbour pointers only ever land on chroma-reference cells.
    mi_uv: Vec<i8>,
    /// Per-mi palette-neighbour grid ([`PaletteNbrKf`], same frame-cropped stamping as
    /// `mi` above): what `xd->above_mbmi->palette_mode_info` /
    /// `xd->left_mbmi->palette_mode_info` project for `get_palette_cache`'s
    /// neighbour-colour merge. Only allocated (`mi_rows x mi_cols`) when
    /// `cfg.allow_screen_content_tools` — empty (never indexed, since `st.allow_palette`
    /// is then always false) otherwise, so non-screen-content frames pay nothing.
    mi_palette: Vec<PaletteNbrKf>,
    /// The CURRENT frame's segment-id map (`cm->cur_frame->seg_map`,
    /// mi_rows x mi_cols): each block stamps its resolved segment id over its
    /// frame-cropped footprint (`set_segment_id`, decodemv.c), and the next
    /// blocks' spatial predictions (`av1_get_spatial_seg_pred`) read their
    /// up-left/up/left cells — always already-decoded positions. Zeroed like
    /// the C's freshly-allocated map; untouched when segmentation is off.
    seg_map: Vec<u8>,
    /// The CfL luma store (one per tile, like `xd->cfl`): sub-8x8 members of a
    /// shared-chroma group accumulate into it across blocks.
    cfl: CflCtx,
    /// The live per-plane `[dc, ac]` dequant rows (`pd->seg_dequant_QTX[0]`,
    /// segment 0): frame-constant from `base_qindex` without delta-q,
    /// recomputed per coded block from the running `current_base_qindex`
    /// carry when `delta_q_present` (`parse_decode_block`, decodeframe.c).
    dequants: [[i16; 2]; 3],
    /// The current block's per-plane QM level (`av1_use_qmatrix` resolved:
    /// `qmatrix_level_{y,u,v}` when the frame uses QM and this block's segment
    /// is not lossless, else the flat `NUM_QM_LEVELS - 1`). Recomputed per
    /// coded block alongside `dequants`; consumed by [`crate::qm::iqmatrix`] at
    /// each `reconstruct_txb`. `[15; 3]` (flat) when the frame doesn't use QM,
    /// so a non-QM frame is byte-identical to the pre-QM path.
    block_qm_level: [usize; 3],
    st: KfBlockState,
    tree: Vec<i8>,
    blocks: Vec<DecodedBlockKf>,
    /// Per-plane restoration-unit params (unit-grid raster order); sized
    /// `horz_units * vert_units` for restored planes, empty otherwise.
    lr_units: [Vec<aom_dsp::entropy::lr::LrUnitInfo>; 3],
    /// `xd->wiener_info` / `xd->sgrproj_info` — the per-plane RU-params
    /// prediction references (`av1_reset_loop_restoration` at tile start).
    lr_refs: aom_dsp::entropy::lr::LrRefState,
    /// This tile's mi-space extent (`xd->tile`) — see [`TileBoundsKf`]. Set
    /// by `start_tile` at the beginning of each tile's decode.
    tile: TileBoundsKf,
    /// When set, this frame is an INTER frame: `decode_block` takes the inter
    /// mode-info + motion-compensation path ([`TileKf::decode_block_inter`])
    /// instead of the KEY intra path. `None` for a KEY frame (the default).
    inter: Option<InterFrameCfg<'c>>,
    /// The tile's inter mode-info CDFs ([`InterCdfs`]), threaded across inter
    /// blocks so they adapt like the intra [`KfFrameContext`]. Reset to defaults
    /// per tile in [`start_tile`]; unused (but harmless) on KEY frames.
    inter_cdfs: InterCdfs,
    /// Reusable dequant + inverse-transform scratch for
    /// [`aom_dsp::recon::reconstruct_txb_into`]. Gate 3: the decoder
    /// reconstructs one transform block at a time, and allocating these two
    /// buffers per block was the largest allocator caller in the decode
    /// profile. Contents are fully overwritten on every use, so reuse is
    /// byte-for-byte identical to a fresh allocation.
    recon_scratch: ReconScratch,
    /// Set when the tile walk hits a corrupt-frame or out-of-envelope
    /// condition on UNTRUSTED input (a malformed bitstream that libaom would
    /// reject with `AOM_CODEC_CORRUPT_FRAME`, or a valid-but-unsupported
    /// feature the current envelope does not decode). Instead of panicking —
    /// a denial-of-service on the untrusted AVIF decode path — the walk sets
    /// this reason string and unwinds via the re-entrant `corrupt` guards; the
    /// `Result`-returning tile-payload entry points surface it as `Err`. `None`
    /// on every conformant in-envelope stream, so the guard is a
    /// never-taken branch and the decode stays byte-identical.
    corrupt: Option<String>,
    /// Set when the tile walk hits a CONFORMANT stream using a tool this build
    /// does not decode — a valid AV1 feature outside the envelope (the
    /// `experimental-video` families with the feature off, plus the other
    /// named out-of-envelope guards). Distinct from `corrupt`: the stream is
    /// well-formed, the tool is unimplemented, so the surfaced error is
    /// `DecodeError::UnsupportedFeature` — never `Malformed`, which would lie
    /// about the input being bad. Same unwind: the re-entrant `is_corrupt`
    /// guards test both channels.
    unsupported: Option<&'static str>,
    /// Set when the caller's stop token cancelled the walk (polled per SB row).
    cancelled: Option<StopReason>,
}

/// Everything a block's decode stages share, in one `Copy` bundle instead of
/// a dozen positional arguments: which mi block this is, its tile-edge
/// availability, the already-decoded neighbours that feed its entropy
/// contexts, the pre-mode read results (`skip`, `cdef_strength`), and the
/// chroma-reference geometry predict and recon both need.
#[derive(Clone, Copy)]
struct BlockCtx {
    mi_row: i32,
    mi_col: i32,
    bsize: usize,
    partition: usize,
    /// `xd->up_available`/`left_available` — TILE edges, not frame edges.
    up_available: bool,
    left_available: bool,
    /// `read_skip_txfm` result (1 = the block codes no residuals).
    skip: i32,
    /// `read_cdef` result — the unit's coded CDEF strength.
    cdef_strength: i32,
    /// `is_chroma_reference` — this block codes the chroma for its group
    /// (sub-8x8 members share one chroma block, coded on the group's
    /// bottom/right member).
    chroma_ref: bool,
    /// setup_pred_plane's odd-position shared-group origin shift.
    adj_row: i32,
    adj_col: i32,
    /// The above/left mode-info cells (`cm->mi` projections).
    above_mi: Option<MiNbrKf>,
    left_mi: Option<MiNbrKf>,
    /// The above/left packed DV neighbour cells (`mi_dv` grid).
    above_dv: Option<DvNbr>,
    left_dv: Option<DvNbr>,
    /// The above/left coded interp filters (`mi_interp` grid), for
    /// `av1_get_pred_context_switchable_interp`.
    above_if: Option<(u8, u8)>,
    left_if: Option<(u8, u8)>,
}

/// A block-decode stage's continuation. `Continue(v)` hands the stage's
/// product to the next stage; `Stop` means the stage already recorded its
/// verdict on `self` — a named refusal (`mark_unsupported`) or a corrupt
/// symbol (`mark_corrupt`) — and the driver exits the block. (Replaces the
/// `Option`/`bool` returns whose `None`/`false` arms meant exactly this.)
enum Stage<T> {
    Continue(T),
    Stop,
}

impl<'c> TileKf<'c> {
    fn new(cfg: &'c KfTileConfig, recon_init: u16) -> Self {
        assert!(cfg.mi_rows > 0 && cfg.mi_cols > 0, "empty frame");
        assert!(matches!(cfg.bd, 8 | 10 | 12), "bd must be 8/10/12");
        let (ss_x, ss_y) = (cfg.subsampling_x, cfg.subsampling_y);
        assert!(
            ss_x < 2 && ss_y < 2 && (ss_x, ss_y) != (0, 1),
            "(0,1) is 4:4:0 — not an AV1 config"
        );
        assert!(
            !cfg.delta_q_present || cfg.base_qindex > 0,
            "delta_q_present requires base_qindex > 0 (the C frame header only codes it then)"
        );
        assert!(
            !cfg.delta_lf_present || cfg.delta_q_present,
            "delta_lf_present is nested inside delta_q_present in the C frame header"
        );
        if !cfg.monochrome {
            // C set_mb_mi aligns frame mi dims to 8 px, so a subsampled axis is
            // always even — shared-chroma groups never straddle the frame edge.
            assert!(
                (ss_x == 0 || (cfg.mi_cols as usize).is_multiple_of(2))
                    && (ss_y == 0 || (cfg.mi_rows as usize).is_multiple_of(2)),
                "subsampled axes require even mi dimensions"
            );
        }
        // Derived segmentation facts (av1_calculate_segdata) + the per-segment
        // SEG_LVL_SKIP mask the skip read resolves against.
        let (segid_preskip, last_active_segid) = calculate_segdata(&cfg.seg);
        let seg_skip_feature: [bool; MAX_SEGMENTS] =
            std::array::from_fn(|i| cfg.seg.feature_mask[i] & (1 << SEG_LVL_SKIP) != 0);
        // coded_lossless (C's is_coded_lossless, decodeframe.c): every segment
        // lossless (effective qindex 0 with all plane dc/ac deltas zero —
        // `xd->lossless[i]`), or `base_qindex == 0` with segmentation off. It
        // forces the per-block transform to TX_4X4 + the 4x4 WHT and narrows
        // is_cfl_allowed to BLOCK_4X4. A MIXED frame (some-but-not-all segments
        // lossless) is rejected in parse_frame_header, so within a tile the
        // lossless status is uniform and this single flag drives every block.
        let plane_deltas_zero = cfg.y_dc_delta_q == 0
            && cfg.u_dc_delta_q == 0
            && cfg.u_ac_delta_q == 0
            && cfg.v_dc_delta_q == 0
            && cfg.v_ac_delta_q == 0;
        let coded_lossless = plane_deltas_zero
            && if cfg.seg.enabled {
                (0..MAX_SEGMENTS).all(|i| av1_get_qindex(&cfg.seg, i, cfg.base_qindex) == 0)
            } else {
                cfg.base_qindex == 0
            };
        if cfg.seg.enabled {
            debug_assert!(
                coded_lossless
                    || !(0..=last_active_segid as usize).any(|i| {
                        plane_deltas_zero && av1_get_qindex(&cfg.seg, i, cfg.base_qindex) == 0
                    }),
                "mixed lossless segments reached TileKf::new (rejected upstream)"
            );
        }
        // `seq_params->sb_size`: mib_size = mi_size_high[sb_size] (16 or 32
        // mi/side), sb_size_block = the partition-tree root BLOCK_SIZE.
        let mib_size: i32 = if cfg.sb_size_128 { 2 * SB_MI } else { SB_MI };
        let sb_size_block: usize = if cfg.sb_size_128 {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        let aligned_mi_cols =
            (cfg.mi_cols as usize).div_ceil(mib_size as usize) * mib_size as usize;
        let aligned_mi_rows =
            (cfg.mi_rows as usize).div_ceil(mib_size as usize) * mib_size as usize;
        let stride = aligned_mi_cols * 4;
        let stride_uv = if cfg.monochrome { 0 } else { stride >> ss_x };
        let uv_len = if cfg.monochrome {
            0
        } else {
            stride_uv * ((aligned_mi_rows * 4) >> ss_y)
        };
        let st = KfBlockState {
            segid_preskip,
            seg_enabled: cfg.seg.enabled,
            // KEY frames force update_map = 1 when segmentation is enabled
            // (setup_segmentation's PRIMARY_REF_NONE arm).
            update_map: cfg.seg.enabled,
            seg_pred: 0,
            seg_cdf_num: 0,
            last_active_segid,
            seg_skip_feature,
            mi_row: 0,
            mi_col: 0,
            mib_size,
            sb_size: sb_size_block,
            bsize: sb_size_block,
            coded_lossless,
            allow_intrabc: cfg.allow_intrabc,
            cdef_bits: cfg.cdef_bits,
            dq_present: cfg.delta_q_present,
            dlf_present: cfg.delta_lf_present,
            dlf_multi: cfg.delta_lf_multi,
            num_planes: if cfg.monochrome { 1 } else { 3 },
            dq_res: cfg.delta_q_res,
            dlf_res: cfg.delta_lf_res,
            monochrome: cfg.monochrome,
            is_chroma_ref: !cfg.monochrome, // 4:4:4 when chroma is modelled
            cfl_allowed: false,
            allow_palette: false,
            bit_depth: cfg.bd,
            // The mode-dependent real gate is applied via the follow-up
            // read_filter_intra_mode_info call; the in-driver read never fires.
            filter_allowed: false,
            mb_to_top_edge: 0,
            has_above: false,
            has_left: false,
            cdef_transmitted: [false; 4],
            // xd->current_base_qindex = quant_params.base_qindex per tile
            // (decode_tile setup, decodeframe.c); the delta-lf carries start
            // at zero (av1_reset_loop_filter_delta).
            current_base_qindex: cfg.base_qindex,
            xd_delta_lf: [0; 4],
            xd_delta_lf_from_base: 0,
        };
        // The lowbd (u8) plane representation routing key: bit depth 8. The
        // `recon_init <= 255` guard keeps the availability-canary roundtrip
        // tests (which fill planes with out-of-range u16 patterns on purpose)
        // on the u16 representation; every real bd8 decode (init 0) is LowBd.
        // Phase A: LowBd planes DELEGATE every kernel to the highbd path via
        // widen/narrow (see `plane`), byte-identical by construction.
        let lowbd = cfg.bd == 8 && recon_init <= 0xFF;
        let mut t = TileKf {
            cfg,
            recon: ReconPlane::filled(lowbd, stride * aligned_mi_rows * 4, recon_init),
            stride,
            recon_u: ReconPlane::filled(lowbd, uv_len, recon_init),
            recon_v: ReconPlane::filled(lowbd, uv_len, recon_init),
            stride_uv,
            wide_rect: Vec::new(),
            wide_apron: Vec::new(),
            above_e: [
                vec![0; aligned_mi_cols],
                vec![0; aligned_mi_cols],
                vec![0; aligned_mi_cols],
            ],
            left_e: [[0; 32]; 3],
            above_p: vec![0; aligned_mi_cols],
            left_p: [0; 32],
            above_t: vec![TXFM_CTX_INIT; aligned_mi_cols],
            left_t: [TXFM_CTX_INIT; 32],
            txfm_partition: DEFAULT_TXFM_PARTITION_CDF,
            mi: vec![
                MiNbrKf {
                    y_mode: 0,
                    skip_txfm: 0
                };
                (cfg.mi_rows * cfg.mi_cols) as usize
            ],
            // `DvNbrPacked`, not `DvNbr`: an array of `i32` is zero-specialised
            // by `std` and so comes from `calloc`, where the struct form is
            // written element by element — 12.0-12.8 ms at 4096x4096 vs 0.003 ms
            // (GitHub #17). `DvNbr::default()` is all-zero, so the zeroed
            // mapping IS the default grid.
            mi_dv: vec![[0i32; DV_NBR_SLOTS]; (cfg.mi_rows * cfg.mi_cols) as usize],
            mi_interp: vec![(0u8, 0u8); (cfg.mi_rows * cfg.mi_cols) as usize],
            frame_mvs: vec![
                MvRefCell::default();
                (((cfg.mi_rows + 1) >> 1) * ((cfg.mi_cols + 1) >> 1)) as usize
            ],
            base_inter_cdfs: InterCdfs::defaults(),
            base_txfm_partition: DEFAULT_TXFM_PARTITION_CDF,
            luma_tt: if cfg.allow_intrabc && !cfg.monochrome {
                vec![0u8; (cfg.mi_rows * cfg.mi_cols) as usize]
            } else {
                Vec::new()
            },
            mi_uv: vec![0; (cfg.mi_rows * cfg.mi_cols) as usize],
            mi_palette: if cfg.allow_screen_content_tools {
                vec![PaletteNbrKf::default(); (cfg.mi_rows * cfg.mi_cols) as usize]
            } else {
                Vec::new()
            },
            seg_map: vec![0; (cfg.mi_rows * cfg.mi_cols) as usize],
            cfl: CflCtx::new(ss_x as i32, ss_y as i32),
            // setup_segmentation_dequant: the frame-level dequant rows from
            // base_qindex (the live values until a per-block recompute).
            dequants: plane_dequants(cfg, cfg.base_qindex),
            // Frame-level QM levels (segment 0; recomputed per block below).
            // Flat when QM is off, so the flat dequant matches the pre-QM path.
            block_qm_level: frame_qm_levels(cfg, 0),
            st,
            tree: Vec::new(),
            blocks: Vec::new(),
            lr_units: std::array::from_fn(|p| {
                if cfg.lr.frame_restoration_type[p] == aom_dsp::entropy::lr::RESTORE_NONE {
                    Vec::new()
                } else {
                    let (hu, vu) = cfg.lr.plane_units(p, ss_x, ss_y);
                    vec![aom_dsp::entropy::lr::LrUnitInfo::default(); (hu * vu) as usize]
                }
            }),
            lr_refs: aom_dsp::entropy::lr::LrRefState::default(),
            tile: TileBoundsKf::whole_frame(cfg),
            inter: None,
            inter_cdfs: InterCdfs::defaults(),
            recon_scratch: ReconScratch::default(),
            corrupt: None,
            unsupported: None,
            cancelled: None,
        };
        // Run the same per-tile reset `start_tile` applies to any later tile
        // — for the first (or only) tile this re-touches already-fresh state
        // (the arrays above are already zeroed/defaulted), but keeps `new`
        // and `start_tile` as the ONE place that logic lives.
        let whole_frame = TileBoundsKf::whole_frame(cfg);
        t.start_tile(whole_frame);
        t
    }

    /// Flag the current frame as corrupt / out-of-envelope and unwind the walk.
    /// The first reason wins (later re-entrant guards short-circuit before
    /// reaching a second site). Cold + out-of-line: never taken on a
    /// conformant in-envelope stream, so the decode of valid input is
    /// unaffected. See [`TileKf::corrupt`].
    #[cold]
    #[inline(never)]
    fn mark_corrupt(&mut self, reason: impl Into<String>) {
        if self.corrupt.is_none() && self.unsupported.is_none() {
            self.corrupt = Some(reason.into());
        }
    }

    /// Flag the frame as a CONFORMANT stream using a tool outside this build's
    /// decode envelope and unwind the walk — the `unsupported` twin of
    /// [`mark_corrupt`], surfacing as `DecodeError::UnsupportedFeature` instead
    /// of `Malformed`. First reason wins; never taken on a conformant
    /// in-envelope stream. See [`TileKf::unsupported`].
    #[cold]
    #[inline(never)]
    fn mark_unsupported(&mut self, name: &'static str) {
        if self.corrupt.is_none() && self.unsupported.is_none() {
            self.unsupported = Some(name);
        }
    }

    /// True once [`mark_corrupt`] or [`mark_unsupported`] has fired — the
    /// re-entrant walk guards test this to stop decoding a poisoned frame.
    #[inline]
    fn is_corrupt(&self) -> bool {
        self.corrupt.is_some() || self.unsupported.is_some()
    }

    /// Reset the per-TILE transient state at the start of a new tile's
    /// decode (`decode_tile`'s prologue + `decode_tiles`' per-tile setup,
    /// decodeframe.c): `av1_zero_above_context` — the tile's OWN column-range
    /// slice of `above_e`/`above_p`/`above_t` (chroma planes additionally
    /// ss_x-scaled), NOT the whole frame-wide array: tiles in the same tile
    /// row conceptually share one underlying per-tile-row buffer in C
    /// (`above_contexts->entropy[plane][tile_row]`, absolute-mi_col-indexed);
    /// reusing ONE array across every tile (rows and columns alike) and
    /// zeroing only the incoming tile's own slice is bit-exact for a
    /// single-threaded sequential tile walk (no tile ever reads outside its
    /// own column range, and every tile's own slice is freshly zeroed right
    /// before that tile's first read of it) — `av1_reset_loop_filter_delta`
    /// (delta-lf carries), `av1_reset_loop_restoration` (wiener/sgrproj
    /// prediction refs), `cfl_init` (the CfL store — `av1_init_macroblockd`,
    /// called per tile in `decode_tiles`, resets it via `cfl_init`), and
    /// `xd->current_base_qindex = quant_params.base_qindex` (the delta-q
    /// carry restarts at the frame base every tile, `decode_tiles`) + the
    /// frame-level dequant recompute that follows from it. Left context
    /// (`av1_zero_left_context`) is NOT reset here — it is a per-SB-ROW
    /// reset (`decode_one_tile`'s row loop), independent of tile boundaries
    /// (it already fires for the first SB row of every tile, same as any
    /// other row).
    fn start_tile(&mut self, tile: TileBoundsKf) {
        let cfg = self.cfg;
        let (ss_x, ss_y) = (cfg.subsampling_x, cfg.subsampling_y);
        let mib_size = self.st.mib_size as usize;
        let width = (tile.mi_col_end - tile.mi_col_start) as usize;
        let aligned_width = width.div_ceil(mib_size) * mib_size;
        let a0 = tile.mi_col_start as usize;
        self.above_e[0][a0..a0 + aligned_width].fill(0);
        if !cfg.monochrome {
            let uv_a0 = a0 >> ss_x;
            let uv_len = aligned_width >> ss_x;
            self.above_e[1][uv_a0..uv_a0 + uv_len].fill(0);
            self.above_e[2][uv_a0..uv_a0 + uv_len].fill(0);
        }
        self.above_p[a0..a0 + aligned_width].fill(0);
        self.above_t[a0..a0 + aligned_width].fill(TXFM_CTX_INIT);
        // Per-tile fresh var-tx CDF, mirroring the per-tile `KfFrameContext`
        // reload (`tile_data->tctx = *cm->fc`); adapts within the tile only.
        // The base is the frame's loaded context: defaults for
        // `primary_ref = NONE`, else the primary reference's saved context.
        self.txfm_partition = self.base_txfm_partition;
        // Same per-tile reload for the inter mode-info CDFs; they then adapt
        // across the tile's inter blocks.
        self.inter_cdfs = self.base_inter_cdfs;

        self.cfl = CflCtx::new(ss_x as i32, ss_y as i32);
        self.lr_refs = aom_dsp::entropy::lr::LrRefState::default();
        self.st.xd_delta_lf = [0; 4];
        self.st.xd_delta_lf_from_base = 0;
        self.st.current_base_qindex = cfg.base_qindex;
        self.dequants = plane_dequants(cfg, cfg.base_qindex);
        self.tile = tile;
    }

    /// Decode one tile: the `decode_tile` SB row/col loop within
    /// `self.tile`'s bounds (`start_tile` must have been called first — sets
    /// `self.tile` plus the per-tile context/CfL/LR-ref/delta-lf/qindex
    /// resets). Left contexts are zeroed once per SB row (fires for every
    /// row of every tile, matching `av1_zero_left_context`'s per-row call
    /// inside `decode_tile`), each superblock decoded through the recursive
    /// partition walk. The SB-bound checks inside the recursion itself
    /// (`decode_partition`'s early return, `has_rows`/`has_cols`) stay
    /// FRAME-relative (`self.cfg.mi_rows`/`mi_cols`), matching the C
    /// (`cm->mi_params.mi_rows`/`mi_cols`, decodeframe.c) exactly: every
    /// non-final tile boundary is SB-grid-aligned by construction (only the
    /// frame's true bottom/right edge ever clips a partial superblock), so a
    /// tile-rooted SB's recursion never needs to distinguish "my tile's edge"
    /// from "the frame's edge" — they coincide whenever it matters.
    fn decode_one_tile(
        &mut self,
        dec: &mut OdEcDec,
        cdfs: &mut KfFrameContext,
        pulse: Option<&dyn how_far::Pulse>,
    ) {
        use how_far::prelude::*;
        let sb_size = self.st.sb_size;
        let mib_size = self.st.mib_size;
        let mut mi_row = self.tile.mi_row_start;
        while mi_row < self.tile.mi_row_end {
            // Cooperative cancellation + progress: poll the caller's pulse once
            // per superblock row. `None` compiles to a single hoisted branch.
            if let Err(r) = pulse.check() {
                self.cancelled = Some(r);
                return;
            }
            self.left_e = [[0; 32]; 3]; // av1_zero_left_context per SB row (all planes)
            self.left_p = [0; 32];
            self.left_t = [TXFM_CTX_INIT; 32]; // ..incl the left txfm-context bytes
            let mut mi_col = self.tile.mi_col_start;
            while mi_col < self.tile.mi_col_end {
                self.decode_partition(dec, cdfs, mi_row, mi_col, sb_size);
                if self.is_corrupt() {
                    return;
                }
                mi_col += mib_size;
            }
            pulse.advance(1);
            mi_row += mib_size;
        }
    }

    /// Assemble the [`KfTileDecode`] result from the (possibly multi-tile)
    /// accumulated frame state.
    fn into_decode(self) -> KfTileDecode {
        let cfg = self.cfg;
        KfTileDecode {
            recon: self.recon,
            stride: self.stride,
            width: cfg.mi_cols as usize * 4,
            height: cfg.mi_rows as usize * 4,
            recon_u: self.recon_u,
            recon_v: self.recon_v,
            stride_uv: self.stride_uv,
            width_uv: if cfg.monochrome {
                0
            } else {
                (cfg.mi_cols as usize * 4) >> cfg.subsampling_x
            },
            height_uv: if cfg.monochrome {
                0
            } else {
                (cfg.mi_rows as usize * 4) >> cfg.subsampling_y
            },
            tree: self.tree,
            blocks: self.blocks,
            lr_units: self.lr_units,
            corrupt: self.corrupt,
            unsupported: self.unsupported,
            cancelled: self.cancelled,
            saved_ctx: None,
            frame_mvs: self.frame_mvs,
        }
    }

    /// The `xd->above_mbmi` / `xd->left_mbmi` neighbours of the block at
    /// `(mi_row, mi_col)`: the mi-grid entries directly above / left of the
    /// block origin, `None` when off the tile (`up_available`/`left_available`
    /// — `set_mi_row_col` gates `above_mbmi`/`left_mbmi` by exactly these,
    /// TILE-relative, not frame-relative: a block at a tile's own top/left
    /// edge has no available neighbour even when interior to the frame,
    /// though the underlying `mi` grid is frame-persistent and may still
    /// hold a previous tile's stamped data there).
    fn neighbours(&self, mi_row: i32, mi_col: i32) -> (Option<MiNbrKf>, Option<MiNbrKf>) {
        let cols = self.cfg.mi_cols;
        let above = (mi_row > self.tile.mi_row_start)
            .then(|| self.mi[((mi_row - 1) * cols + mi_col) as usize]);
        let left = (mi_col > self.tile.mi_col_start)
            .then(|| self.mi[(mi_row * cols + mi_col - 1) as usize]);
        (above, left)
    }

    /// The shared per-block context: tile-edge availability (`xd->up/left_
    /// available`), the three neighbour projections that feed the entropy
    /// contexts (`mi` mode-info cells, `mi_dv` packed DV cells, `mi_interp`
    /// coded filters) and the chroma-reference geometry
    /// (`is_chroma_reference` + setup_pred_plane's odd-position group shift).
    /// `skip`/`cdef_strength` start at 0 — the pre-mode entropy reads fill
    /// them in place.
    fn block_ctx(&self, mi_row: i32, mi_col: i32, bsize: usize, partition: usize) -> BlockCtx {
        let cfg = self.cfg;
        let cols = cfg.mi_cols;
        let up_available = mi_row > self.tile.mi_row_start;
        let left_available = mi_col > self.tile.mi_col_start;
        // Neighbour projections for the mode-info contexts.
        let (above_mi, left_mi) = self.neighbours(mi_row, mi_col);
        let above_dv = up_available
            .then(|| DvNbr::from_packed(self.mi_dv[((mi_row - 1) * cols + mi_col) as usize]));
        let left_dv = left_available
            .then(|| DvNbr::from_packed(self.mi_dv[(mi_row * cols + mi_col - 1) as usize]));
        // The neighbours' coded interp filters (parallel to `mi_dv`), for
        // `av1_get_pred_context_switchable_interp`. Gated by the same edge
        // availability as `above_dv`/`left_dv`, so they zip cleanly below.
        let above_if =
            up_available.then(|| self.mi_interp[((mi_row - 1) * cols + mi_col) as usize]);
        let left_if = left_available.then(|| self.mi_interp[(mi_row * cols + mi_col - 1) as usize]);
        let chroma_ref = !cfg.monochrome
            && is_chroma_reference(mi_row, mi_col, bsize, cfg.subsampling_x, cfg.subsampling_y);
        let adj_row = if cfg.subsampling_y != 0 && (mi_row & 1) != 0 && MI_SIZE_HIGH[bsize] == 1 {
            mi_row - 1
        } else {
            mi_row
        };
        let adj_col = if cfg.subsampling_x != 0 && (mi_col & 1) != 0 && MI_SIZE_WIDE[bsize] == 1 {
            mi_col - 1
        } else {
            mi_col
        };
        BlockCtx {
            mi_row,
            mi_col,
            bsize,
            partition,
            up_available,
            left_available,
            skip: 0,
            cdef_strength: 0,
            chroma_ref,
            adj_row,
            adj_col,
            above_mi,
            left_mi,
            above_dv,
            left_dv,
            above_if,
            left_if,
        }
    }

    /// `av1_reset_entropy_context` (blockd.c:58): a SKIP block resets its
    /// entropy-context footprint to zero — plane 0 always, chroma planes when
    /// this block is the chroma reference, each over its own plane_bsize
    /// footprint. This is NOT intra-specific: C runs it for every skipped
    /// block before `decode_token_recon_block`, and a skip block reads (and
    /// therefore stamps) no coefficients, so without the reset the footprint
    /// keeps the stale culs of whatever block last occupied those context
    /// cells.
    ///
    /// The port had this only on the intra path. It stayed invisible while the
    /// probe pinned before any block could read across a skipped inter
    /// neighbour's stale cells; the first real victim is mi(44,18) (the first
    /// intra-in-inter block), whose LEFT neighbour mi(44,16) is a skipped inter
    /// block: its stale non-zero culs flip mi(44,18)'s `txb_skip_ctx`, so all
    /// three of its txbs still decode all-zero (the same symbol VALUES C reads)
    /// but off a different `txb_skip_cdf` row — the arithmetic decoder drifts
    /// and the next block's `skip_txfm` reads 0 where C reads 1.
    fn reset_skip_ctx(&mut self, bx: &BlockCtx, skip: i32) {
        if skip == 0 {
            return;
        }
        let cfg = self.cfg;
        let (ss_x, ss_y) = (cfg.subsampling_x, cfg.subsampling_y);
        let bw = MI_SIZE_WIDE[bx.bsize] as usize;
        let bh = MI_SIZE_HIGH[bx.bsize] as usize;
        let a0 = bx.mi_col as usize;
        self.above_e[0][a0..a0 + bw].fill(0);
        let l0 = (bx.mi_row & 31) as usize;
        self.left_e[0][l0..l0 + bh].fill(0);
        if !cfg.monochrome && bx.chroma_ref {
            let plane_bsize = get_plane_block_size(bx.bsize, ss_x, ss_y);
            let (uw, uh) = (
                MI_SIZE_WIDE[plane_bsize] as usize,
                MI_SIZE_HIGH[plane_bsize] as usize,
            );
            let uv_a_base = (bx.adj_col >> ss_x) as usize;
            let uv_l_base = ((bx.adj_row & 31) >> ss_y) as usize;
            for plane in 1..=2 {
                self.above_e[plane][uv_a_base..uv_a_base + uw].fill(0);
                self.left_e[plane][uv_l_base..uv_l_base + uh].fill(0);
            }
        }
    }

    /// Stamp the block's mode info over its frame-cropped mi footprint (the
    /// mi-grid stamp `set_offsets` clips with `x_mis`/`y_mis`).
    fn stamp_mi(&mut self, mi_row: i32, mi_col: i32, bsize: usize, cell: MiNbrKf) {
        let x_mis = MI_SIZE_WIDE[bsize].min(self.cfg.mi_cols - mi_col);
        let y_mis = MI_SIZE_HIGH[bsize].min(self.cfg.mi_rows - mi_row);
        for r in 0..y_mis {
            let base = ((mi_row + r) * self.cfg.mi_cols + mi_col) as usize;
            self.mi[base..base + x_mis as usize].fill(cell);
        }
    }

    /// [`Self::stamp_mi`]'s block-vector twin: stamp the intrabc projection
    /// ([`DvNbr`]) over the block's frame-cropped mi footprint so later blocks'
    /// `av1_find_mv_refs` scans and `get_tx_size_context` inter checks see it.
    fn stamp_dv(&mut self, mi_row: i32, mi_col: i32, bsize: usize, cell: DvNbr) {
        let x_mis = MI_SIZE_WIDE[bsize].min(self.cfg.mi_cols - mi_col);
        let y_mis = MI_SIZE_HIGH[bsize].min(self.cfg.mi_rows - mi_row);
        for r in 0..y_mis {
            let base = ((mi_row + r) * self.cfg.mi_cols + mi_col) as usize;
            self.mi_dv[base..base + x_mis as usize].fill(cell.to_packed());
        }
    }

    /// [`Self::neighbours`]'s palette-info twin — `None` when `mi_palette` is empty
    /// (non-screen-content frames, where it's never allocated).
    fn palette_neighbours(
        &self,
        mi_row: i32,
        mi_col: i32,
    ) -> (Option<PaletteNbrKf>, Option<PaletteNbrKf>) {
        if self.mi_palette.is_empty() {
            return (None, None);
        }
        let cols = self.cfg.mi_cols;
        let above = (mi_row > self.tile.mi_row_start)
            .then(|| self.mi_palette[((mi_row - 1) * cols + mi_col) as usize]);
        let left = (mi_col > self.tile.mi_col_start)
            .then(|| self.mi_palette[(mi_row * cols + mi_col - 1) as usize]);
        (above, left)
    }

    /// [`Self::stamp_mi`]'s palette-info twin — a no-op when `mi_palette` is empty.
    fn stamp_palette(&mut self, mi_row: i32, mi_col: i32, bsize: usize, cell: PaletteNbrKf) {
        if self.mi_palette.is_empty() {
            return;
        }
        let x_mis = MI_SIZE_WIDE[bsize].min(self.cfg.mi_cols - mi_col);
        let y_mis = MI_SIZE_HIGH[bsize].min(self.cfg.mi_rows - mi_row);
        for r in 0..y_mis {
            let base = ((mi_row + r) * self.cfg.mi_cols + mi_col) as usize;
            self.mi_palette[base..base + x_mis as usize].fill(cell);
        }
    }

    /// `av1_set_entropy_contexts` (av1/common/blockd.c): fill the txb's
    /// above/left context footprint (of `plane`, from the plane's context base
    /// indices) with its cul level, zeroing the beyond-frame part when a
    /// non-zero fill crosses the frame edge. `blocks_wide`/`blocks_high` are
    /// the plane block's in-frame extent (`max_block_wide/high(xd,
    /// plane_bsize, plane)`); the edge distances are the block's luma
    /// eighth-pel values.
    #[allow(clippy::too_many_arguments)]
    fn set_entropy_ctx(
        &mut self,
        plane: usize,
        cul: i8,
        a_base: usize,
        l_base: usize,
        blk_row: usize,
        blk_col: usize,
        txw: usize,
        txh: usize,
        blocks_wide: usize,
        blocks_high: usize,
        mb_to_right_edge: i32,
        mb_to_bottom_edge: i32,
    ) {
        let a0 = a_base + blk_col;
        if cul != 0 && mb_to_right_edge < 0 {
            let n = txw.min(blocks_wide.saturating_sub(blk_col));
            self.above_e[plane][a0..a0 + n].fill(cul);
            self.above_e[plane][a0 + n..a0 + txw].fill(0);
        } else {
            self.above_e[plane][a0..a0 + txw].fill(cul);
        }
        let l0 = l_base + blk_row;
        if cul != 0 && mb_to_bottom_edge < 0 {
            let n = txh.min(blocks_high.saturating_sub(blk_row));
            self.left_e[plane][l0..l0 + n].fill(cul);
            self.left_e[plane][l0 + n..l0 + txh].fill(0);
        } else {
            self.left_e[plane][l0..l0 + txh].fill(cul);
        }
    }

    fn decode_block(
        &mut self,
        dec: &mut OdEcDec,
        cdfs: &mut KfFrameContext,
        mi_row: i32,
        mi_col: i32,
        bsize: usize,
        partition: usize,
    ) {
        if self.is_corrupt() {
            return;
        }
        // INTER frame: take the motion-compensation mode-info path. `inter` is
        // `Copy`, so copying it out releases the borrow on `self`.
        if let Some(inter) = self.inter {
            self.decode_block_inter(dec, cdfs, mi_row, mi_col, bsize, partition, &inter);
            return;
        }
        let cfg = self.cfg;
        // set_mi_row_col (av1_common_int.h): TILE-relative, not frame-relative
        // — `xd->up_available = (mi_row > tile->mi_row_start)`. A block at a
        // tile's own top/left edge has no available neighbour even when the
        // tile itself sits interior to the frame (tiles code independently).
        let up_available = mi_row > self.tile.mi_row_start;
        let left_available = mi_col > self.tile.mi_col_start;
        let (ss_x, ss_y) = (cfg.subsampling_x, cfg.subsampling_y);
        // xd->is_chroma_ref (set_mi_row_col): does this block carry the (merged)
        // chroma information? Gates the UV mode-info symbols and the chroma
        // plane loop.
        let chroma_ref = is_chroma_reference(mi_row, mi_col, bsize, ss_x, ss_y);
        // decode_mbmi_block (decodeframe.c:393-401) rejects a >=8x8 block whose
        // chroma plane size is BLOCK_INVALID with AOM_CODEC_CORRUPT_FRAME
        // ("Invalid block size."):
        //
        //   if (bsize >= BLOCK_8X8 && (ss_x || ss_y)) {
        //     const BLOCK_SIZE uv_subsize = av1_ss_size_lookup[bsize][ss_x][ss_y];
        //     if (uv_subsize == BLOCK_INVALID)
        //       aom_internal_error(.., AOM_CODEC_CORRUPT_FRAME, "Invalid block size.");
        //   }
        //
        // The C oracle treats this as UNTRUSTED-INPUT rejection, not as an
        // invariant, so the port must reject too rather than panic. This was an
        // `assert_ne!` justified by "the roundtrip never produces them" — what
        // our own encoder emits says nothing about what a crafted bitstream can
        // reach, and a panic here aborts a caller that cannot catch the unwind
        // path. Byte-inert on every conformant stream: `av1_ss_size_lookup` is
        // BLOCK_INVALID only at ss=(0,1) (4:4:0 — the sequence header cannot
        // code it) and ss=(1,0) (4:2:2), and `decode_partition` already turns
        // the 4:2:2 case away one frame up. Making the check here, where C makes
        // it, means a gap in that guard degrades to an error, not a crash.
        if !cfg.monochrome
            && bsize >= BLOCK_8X8
            && (ss_x != 0 || ss_y != 0)
            && get_plane_block_size(bsize, ss_x, ss_y) == 255
        {
            self.mark_corrupt(format!(
                "corrupt frame: invalid chroma block size — luma bsize {bsize} has no valid \
                 chroma plane size at subsampling ({ss_x},{ss_y})"
            ));
            return;
        }
        // is_cfl_allowed narrows to BLOCK_4X4 when the block is lossless (uniform
        // across the frame in this envelope — mixed is rejected upstream).
        let cfl_allowed =
            !cfg.monochrome && is_cfl_allowed(bsize, self.st.coded_lossless, ss_x, ss_y);
        let (above, left) = self.neighbours(mi_row, mi_col);
        let (above_palette, left_palette) = self.palette_neighbours(mi_row, mi_col);

        // --- decode_mbmi_block: the KEY-frame mode info, every symbol's CDF
        // selected from the frame context by neighbour/block state ---
        self.st.mi_row = mi_row;
        self.st.mi_col = mi_col;
        self.st.bsize = bsize;
        self.st.is_chroma_ref = chroma_ref;
        self.st.cfl_allowed = cfl_allowed;
        self.st.mb_to_top_edge = -(mi_row * 32);
        self.st.has_above = up_available;
        self.st.has_left = left_available;
        // av1_allow_palette (blockd.h): allow_screen_content_tools AND the block's
        // OWN bsize <= MAX_PALETTE_BLOCK_WIDTH/HEIGHT (64x64) AND >= BLOCK_8X8.
        self.st.allow_palette = av1_allow_palette(cfg.allow_screen_content_tools, bsize);
        // read_intra_segment_id's spatial prediction (av1_get_spatial_seg_pred,
        // step 1): the up-left/up/left cells of the CURRENT frame's segment-id
        // map — always positions already decoded and stamped by this walk.
        if cfg.seg.enabled {
            let cols = cfg.mi_cols;
            let cell = |r: i32, c: i32| self.seg_map[(r * cols + c) as usize];
            let (pred, cdf_num) = spatial_seg_pred(
                (up_available && left_available).then(|| cell(mi_row - 1, mi_col - 1)),
                up_available.then(|| cell(mi_row - 1, mi_col)),
                left_available.then(|| cell(mi_row, mi_col - 1)),
            );
            self.st.seg_pred = pred;
            self.st.seg_cdf_num = cdf_num;
        }
        let mut info = read_mb_modes_kf_fc(
            dec,
            cdfs,
            &mut self.st,
            cfg.enable_filter_intra,
            above,
            left,
            above_palette,
            left_palette,
        );
        // libaom rejects a segment_id outside [0, last_active_segid] as
        // AOM_CODEC_CORRUPT_FRAME (read_segment_id, decodemv.c): a malformed
        // bitstream can neg-deinterleave the coded id to a negative or
        // out-of-range value. Reject before it indexes the seg-feature / qmatrix
        // / dequant tables below. Byte-inert on conformant streams.
        if cfg.seg.enabled && (info.segment_id < 0 || info.segment_id > self.st.last_active_segid) {
            self.mark_corrupt(format!(
                "corrupt frame: segment_id {} out of range [0, {}]",
                info.segment_id, self.st.last_active_segid
            ));
            return;
        }
        // Intra block copy: read_mb_modes_kf_fc has already read use_intrabc and,
        // when set, the RAW block-vector difference into info.dv_row/dv_col.
        // Resolve the final DV here — the predictor scan (av1_find_mv_refs at
        // INTRA_FRAME + av1_find_best_ref_mvs, then av1_find_ref_dv / assign_dv)
        // reads the decoded-so-far mi grid, which the driver owns (not the
        // entropy layer). The C bitstream order is preserved: the use_intrabc
        // symbol and the mv-diff were read in read_intrabc_info; the predictor
        // derivation here reads no bits.
        if info.use_intrabc != 0 {
            let dv_tile = DvTileBounds {
                mi_row_start: self.tile.mi_row_start,
                mi_row_end: self.tile.mi_row_end,
                mi_col_start: self.tile.mi_col_start,
                mi_col_end: self.tile.mi_col_end,
            };
            let mib_size = self.st.mib_size;
            let grid = MiDvGrid {
                mi_dv: &self.mi_dv,
                cols: cfg.mi_cols,
                rows: cfg.mi_rows,
                mi_row,
                mi_col,
            };
            let (nearest_r, nearest_c, near_r, near_c) = find_dv_ref_mvs(
                mi_row,
                mi_col,
                bsize,
                partition,
                up_available,
                left_available,
                dv_tile,
                cfg.mi_rows,
                cfg.mi_cols,
                mib_size,
                grid,
            );
            // A non-conformant intrabc block-vector fails `av1_is_dv_valid`
            // (out of the allowed on-screen/wavefront region) — libaom rejects
            // the frame (AOM_CODEC_CORRUPT_FRAME). Mark corrupt and unwind the
            // walk instead of panicking on untrusted input. Byte-inert on
            // conformant streams (a valid DV always validates).
            if aom_dsp::trace_on!(aom_dsp::trace::Trace::Dv) {
                aom_dsp::trace_out!(
                    "[dv] mi({mi_col},{mi_row}) bsize={bsize} part={partition:?} \
                     diff=({},{}) ref=({nearest_r},{nearest_c})/({near_r},{near_c})",
                    info.dv_row,
                    info.dv_col
                );
            }
            let Some((dv_row, dv_col)) = assign_and_validate_dv(
                (nearest_r, nearest_c),
                (near_r, near_c),
                info.dv_row,
                info.dv_col,
                self.tile.mi_row_start,
                mib_size,
                mi_row,
                mi_col,
                bsize,
                dv_tile,
                mib_size.trailing_zeros() as i32,
                chroma_ref,
                self.st.num_planes,
                ss_x as i32,
                ss_y as i32,
            ) else {
                aom_dsp::trace_out!(
                    "[dvbad] mi({mi_col},{mi_row}) bsize={bsize} part={partition:?} \
                     dv=({},{}) ref=({nearest_r},{nearest_c})/({near_r},{near_c}) \
                     tile_row_start={}",
                    info.dv_row,
                    info.dv_col,
                    self.tile.mi_row_start
                );
                self.mark_corrupt(
                    "corrupt frame: intrabc DV failed validity (non-conformant stream)",
                );
                return;
            };
            info.dv_row = dv_row;
            info.dv_col = dv_col;
        }
        let bx = self.block_ctx(mi_row, mi_col, bsize, partition);
        self.decode_intra_block_body(dec, cdfs, info, &bx);
    }

    /// The per-SB restoration-unit parameter reads
    /// (`loop_restoration_read_sb_coeffs` over the
    /// `av1_loop_restoration_corners_in_sb` rectangle, decodeframe.c:1325):
    /// plane-major, then unit-grid raster order within the SB's rectangle.
    fn read_lr_units(
        &mut self,
        dec: &mut OdEcDec,
        cdfs: &mut KfFrameContext,
        mi_row: i32,
        mi_col: i32,
    ) {
        use aom_dsp::entropy::lr;
        let num_planes = if self.cfg.monochrome { 1 } else { 3 };
        let (ss_x, ss_y) = (self.cfg.subsampling_x, self.cfg.subsampling_y);
        for plane in 0..num_planes {
            let frt = self.cfg.lr.frame_restoration_type[plane];
            if frt == lr::RESTORE_NONE {
                continue;
            }
            let Some((rcol0, rcol1, rrow0, rrow1)) = lr::lr_corners_in_sb(
                &self.cfg.lr,
                plane,
                ss_x,
                ss_y,
                mi_row,
                mi_col,
                self.st.mib_size,
                self.st.mib_size,
            ) else {
                continue;
            };
            let (hu, _) = self.cfg.lr.plane_units(plane, ss_x, ss_y);
            for rrow in rrow0..rrow1 {
                for rcol in rcol0..rcol1 {
                    let unit_idx = (rrow * hu + rcol) as usize;
                    self.lr_units[plane][unit_idx] = lr::read_lr_unit(
                        dec,
                        frt,
                        plane,
                        &mut self.lr_refs,
                        &mut cdfs.switchable_restore,
                        &mut cdfs.wiener_restore,
                        &mut cdfs.sgrproj_restore,
                    );
                }
            }
        }
    }

    /// `decode_partition` (decodeframe.c): the recursive partition walk. Reads
    /// the partition symbol per in-frame node (forced NONE below 8x8; the 2-way
    /// edge gathers and forced SPLIT are inside `read_partition`), dispatches the
    /// leaf blocks in the exact `DEC_BLOCK` order, and stamps the neighbour
    /// partition context.
    fn decode_partition(
        &mut self,
        dec: &mut OdEcDec,
        cdfs: &mut KfFrameContext,
        mi_row: i32,
        mi_col: i32,
        bsize: usize,
    ) {
        // Poison guard: once a corrupt / out-of-envelope condition is flagged,
        // every subsequent recursion no-ops so the walk unwinds cleanly.
        if self.is_corrupt() {
            return;
        }
        if mi_row >= self.cfg.mi_rows || mi_col >= self.cfg.mi_cols {
            return;
        }
        // decode_partition's parse arm (decodeframe.c:1325-1343): at the
        // superblock root, the parameters of every restoration unit whose
        // top-left corner falls in this SB are coded here, per plane, before
        // the SB's first partition symbol (av1_loop_restoration_corners_in_sb
        // returns 0 for any bsize != cm->seq_params->sb_size — the ACTUAL
        // configured SB root, BLOCK_64X64 or BLOCK_128X128 — so only the
        // root fires).
        if bsize == self.st.sb_size {
            self.read_lr_units(dec, cdfs, mi_row, mi_col);
        }
        let hbs = MI_SIZE_WIDE[bsize] / 2;
        let quarter_step = MI_SIZE_WIDE[bsize] / 4;
        let has_rows = (mi_row + hbs) < self.cfg.mi_rows;
        let has_cols = (mi_col + hbs) < self.cfg.mi_cols;
        let p = if bsize < BLOCK_8X8 {
            PARTITION_NONE
        } else {
            let ctx = partition_plane_context(
                &self.above_p,
                &self.left_p,
                mi_row as usize,
                mi_col as usize,
                bsize,
            ) as usize;
            let pr = read_partition(
                dec,
                &mut cdfs.partition[ctx],
                partition_cdf_length(bsize),
                has_rows,
                has_cols,
                bsize,
            ) as usize;
            if aom_dsp::trace_on!(aom_dsp::trace::Trace::Part) {
                aom_dsp::trace_out!(
                    "[dp] mi({mi_row},{mi_col}) bs={bsize} ctx={ctx} part={pr} tell={}",
                    dec.tell_frac() as i32
                );
            }
            pr
        };
        self.tree.push(p as i8);
        let subsize = get_partition_subsize(bsize, p as i32) as usize;
        // A partition value whose subsize is BLOCK_INVALID is a corrupt frame
        // (a malformed bitstream decoded an out-of-range partition for this
        // bsize). libaom rejects it; the port must not index tables with it.
        if subsize == 255 {
            self.mark_corrupt(format!(
                "corrupt frame: invalid partition {p} for bsize {bsize}"
            ));
            return;
        }
        // Conformance (decode_partition, decodeframe.c:1359-1371): a partition
        // whose sub-block subsamples to an invalid chroma block size is a
        // corrupt frame — libaom aborts it with AOM_CODEC_CORRUPT_FRAME BEFORE
        // the block is created. This is what makes the PORTRAIT luma sizes
        // (which map to BLOCK_INVALID at ss=(1,0)) structurally impossible in a
        // conformant 4:2:2 stream, so the chroma loop filter / reconstruction
        // never index max_txsize_rect_lookup[BLOCK_INVALID]. Scoped to 4:2:2
        // (the only mode where a valid partition subsize can subsample to
        // BLOCK_INVALID; equivalent to C's check for every conformant stream).
        // Inert for conformant streams — exercised, and proven non-firing, by
        // the 14-stream 4:2:2 gate in real_bitstream.rs.
        if self.cfg.subsampling_x == 1
            && self.cfg.subsampling_y == 0
            && get_plane_block_size(subsize, self.cfg.subsampling_x, self.cfg.subsampling_y) == 255
        {
            self.mark_corrupt(format!(
                "4:2:2 corrupt frame: block size index {subsize} invalid with subsampling (1,0)"
            ));
            return;
        }
        let bsize2 = get_partition_subsize(bsize, PARTITION_SPLIT as i32) as usize;

        match p {
            PARTITION_NONE => self.decode_block(dec, cdfs, mi_row, mi_col, subsize, p),
            PARTITION_HORZ => {
                self.decode_block(dec, cdfs, mi_row, mi_col, subsize, p);
                if has_rows {
                    self.decode_block(dec, cdfs, mi_row + hbs, mi_col, subsize, p);
                }
            }
            PARTITION_VERT => {
                self.decode_block(dec, cdfs, mi_row, mi_col, subsize, p);
                if has_cols {
                    self.decode_block(dec, cdfs, mi_row, mi_col + hbs, subsize, p);
                }
            }
            PARTITION_SPLIT => {
                self.decode_partition(dec, cdfs, mi_row, mi_col, subsize);
                self.decode_partition(dec, cdfs, mi_row, mi_col + hbs, subsize);
                self.decode_partition(dec, cdfs, mi_row + hbs, mi_col, subsize);
                self.decode_partition(dec, cdfs, mi_row + hbs, mi_col + hbs, subsize);
            }
            PARTITION_HORZ_A => {
                self.decode_block(dec, cdfs, mi_row, mi_col, bsize2, p);
                self.decode_block(dec, cdfs, mi_row, mi_col + hbs, bsize2, p);
                self.decode_block(dec, cdfs, mi_row + hbs, mi_col, subsize, p);
            }
            PARTITION_HORZ_B => {
                self.decode_block(dec, cdfs, mi_row, mi_col, subsize, p);
                self.decode_block(dec, cdfs, mi_row + hbs, mi_col, bsize2, p);
                self.decode_block(dec, cdfs, mi_row + hbs, mi_col + hbs, bsize2, p);
            }
            PARTITION_VERT_A => {
                self.decode_block(dec, cdfs, mi_row, mi_col, bsize2, p);
                self.decode_block(dec, cdfs, mi_row + hbs, mi_col, bsize2, p);
                self.decode_block(dec, cdfs, mi_row, mi_col + hbs, subsize, p);
            }
            PARTITION_VERT_B => {
                self.decode_block(dec, cdfs, mi_row, mi_col, subsize, p);
                self.decode_block(dec, cdfs, mi_row, mi_col + hbs, bsize2, p);
                self.decode_block(dec, cdfs, mi_row + hbs, mi_col + hbs, bsize2, p);
            }
            PARTITION_HORZ_4 => {
                for i in 0..4 {
                    let this_mi_row = mi_row + i * quarter_step;
                    if i > 0 && this_mi_row >= self.cfg.mi_rows {
                        break;
                    }
                    self.decode_block(dec, cdfs, this_mi_row, mi_col, subsize, p);
                }
            }
            PARTITION_VERT_4 => {
                for i in 0..4 {
                    let this_mi_col = mi_col + i * quarter_step;
                    if i > 0 && this_mi_col >= self.cfg.mi_cols {
                        break;
                    }
                    self.decode_block(dec, cdfs, mi_row, this_mi_col, subsize, p);
                }
            }
            _ => unreachable!("invalid partition type {p}"),
        }
        update_ext_partition_context(
            &mut self.above_p,
            &mut self.left_p,
            mi_row,
            mi_col,
            subsize,
            bsize,
            p as i32,
        );
    }
}

#[cfg(feature = "__internals")]
pub use tile_drivers::*;
#[cfg(not(feature = "__internals"))]
#[allow(unused_imports)]
pub(crate) use tile_drivers::*;

#[cfg_attr(not(feature = "__internals"), allow(dead_code))]
mod tile_drivers {
    use super::*;

    /// Decode one KEY-frame luma tile spanning the WHOLE FRAME (the single-tile
    /// envelope, `TileBoundsKf::whole_frame`): the `decode_tile` SB row/col loop
    /// — above contexts zeroed once, left contexts zeroed per SB row, each
    /// superblock decoded through the recursive partition walk with the per-leaf
    /// mode-info → coefficient → predict → reconstruct interleave.
    ///
    /// `recon_init` fills the reconstruction plane before decoding; a conformant
    /// walk never *reads* an unwritten pixel (the availability logic only exposes
    /// previously reconstructed samples), so the roundtrip test gives encoder and
    /// decoder different fills to turn any availability bug into a hard mismatch.
    ///
    /// For `TileInfoHeader::{cols,rows}` > 1x1, use [`decode_frame_tiles_kf`].
    pub fn decode_tile_kf(
        dec: &mut OdEcDec,
        cfg: &KfTileConfig,
        cdfs: &mut KfFrameContext,
        recon_init: u16,
    ) -> KfTileDecode {
        let mut t = TileKf::new(cfg, recon_init);
        t.decode_one_tile(dec, cdfs, None);
        t.into_decode()
    }

    /// Decode a KEY frame with `tiles.len()` tiles (`tiles.len() == 1` is exactly
    /// [`decode_tile_kf`]'s envelope, byte-for-byte — both build a fresh
    /// [`TileKf`], `start_tile` it once, and run one [`TileKf::decode_one_tile`]).
    ///
    /// Each tile gets: `av1_tile_init`'s bounds ([`TileBytesKf::bounds`]), a
    /// FRESH [`KfFrameContext`] (`tile_data->tctx = *cm->fc`, decodeframe.c's
    /// per-tile setup — CDF adaptation does NOT carry across tiles; every tile
    /// starts from the same default/base-qindex context and independently
    /// adapts), and a fresh [`OdEcDec`] over its own byte slice. Tiles are
    /// decoded in the given (raster, `tile_row`-major) order into ONE shared
    /// frame-aligned reconstruction: the recon planes and the mi/seg_map grids
    /// are frame-persistent across all tiles (each tile writes only its own
    /// `[mi_row_start, mi_row_end) x [mi_col_start, mi_col_end)` region; a block
    /// at a tile's own top/left edge never reads a neighbouring tile's data even
    /// though the underlying grids are shared — see [`TileBoundsKf`]).
    ///
    /// NOT modelled: the `context_update_tile_id` tile's post-decode adapted
    /// CDFs becoming the frame's saved context (`REFRESH_FRAME_CONTEXT_BACKWARD`,
    /// decodeframe.c:5489, `*cm->fc = pbi->tile_data[context_update_tile_id].tctx`).
    /// That save only affects OTHER frames that reference this one as
    /// `primary_ref_frame` (inter prediction's CDF carry-in) — it has zero effect
    /// on this frame's own pixels, and this driver decodes exactly one KEY frame
    /// per call with no forward reference chain, so the saved context is never
    /// read back. Multiple tile GROUPS (a frame's tiles split across more than
    /// one `OBU_TILE_GROUP`) are also out of scope — see `frame.rs`.
    /// [`decode_frame_tiles_kf`] with a cooperative [`enough::Stop`] token —
    /// delegates to [`decode_frame_tiles_kf_pulse`] via [`how_far::StopOnly`].
    pub fn decode_frame_tiles_kf(
        tiles: &[TileBytesKf],
        cfg: &KfTileConfig,
        recon_init: u16,
        stop: Option<&dyn enough::Stop>,
    ) -> KfTileDecode {
        with_stop_pulse(stop, |pulse| {
            decode_frame_tiles_kf_pulse(tiles, cfg, recon_init, pulse)
        })
    }

    /// [`decode_frame_tiles_kf`] with a cooperative [`how_far::Pulse`] token.
    pub fn decode_frame_tiles_kf_pulse(
        tiles: &[TileBytesKf],
        cfg: &KfTileConfig,
        recon_init: u16,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> KfTileDecode {
        decode_frame_tiles_kf_ctx_pulse(tiles, cfg, recon_init, None, 0, pulse)
    }

    /// [`decode_frame_tiles_kf`] with an explicit BASE entropy context and the
    /// `context_update_tile_id` whose end-of-tile adapted CDFs become the frame's
    /// saved context ([`KfTileDecode::saved_ctx`], `REFRESH_FRAME_CONTEXT_BACKWARD`).
    /// `base_ctx = None` loads the qindex defaults (`primary_ref = NONE`, exactly
    /// the old behaviour); a KEY frame is always `primary_ref = NONE` but its
    /// SAVED context feeds later inter frames, so the multi-frame driver calls
    /// this form.
    pub fn decode_frame_tiles_kf_ctx(
        tiles: &[TileBytesKf],
        cfg: &KfTileConfig,
        recon_init: u16,
        base_ctx: Option<&FrameContexts>,
        context_update_tile_id: i32,
        stop: Option<&dyn enough::Stop>,
    ) -> KfTileDecode {
        with_stop_pulse(stop, |pulse| {
            decode_frame_tiles_kf_ctx_pulse(
                tiles,
                cfg,
                recon_init,
                base_ctx,
                context_update_tile_id,
                pulse,
            )
        })
    }

    /// [`decode_frame_tiles_kf_ctx`] with a cooperative [`how_far::Pulse`] token.
    pub fn decode_frame_tiles_kf_ctx_pulse(
        tiles: &[TileBytesKf],
        cfg: &KfTileConfig,
        recon_init: u16,
        base_ctx: Option<&FrameContexts>,
        context_update_tile_id: i32,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> KfTileDecode {
        use how_far::prelude::*;
        assert!(!tiles.is_empty(), "at least one tile");
        let mut t = TileKf::new(cfg, recon_init);
        if let Some(b) = base_ctx {
            t.base_inter_cdfs = b.inter;
            t.base_txfm_partition = b.kf.txfm_partition;
        }
        let mut saved: Option<Box<FrameContexts>> = None;
        for (tile_idx, tb) in tiles.iter().enumerate() {
            // Poll at each tile boundary too (SB-row polling in `decode_one_tile`
            // gives finer granularity within a tile).
            if let Err(r) = pulse.check() {
                t.cancelled = Some(r);
                break;
            }
            let mut dec = OdEcDec::new(tb.bytes);
            // `av1/decoder/decodeframe.c`: `r->allow_update_cdf = allow_update_cdf`
            // where `allow_update_cdf = (!large_scale) && !disable_cdf_update`. The
            // single-tile KEY frame is never `large_scale`, so the reader adapts
            // CDFs iff `!disable_cdf_update`. Gates BOTH the mode-info symbol reads
            // (partition/intra/mv/... via `read_symbol`) AND the coefficient reads
            // (`aom_dsp::txb::read_coeffs_txb_full`, whose `rsym` delegates to
            // `read_symbol`), since `read_symbol` is the sole `update_cdf` site.
            dec.allow_update_cdf = !cfg.disable_cdf_update;
            let mut cdfs = match base_ctx {
                Some(b) => b.kf.clone(),
                None => KfFrameContext::default_for_qindex(cfg.base_qindex),
            };
            t.start_tile(tb.bounds);
            t.decode_one_tile(&mut dec, &mut cdfs, pulse);
            if tile_idx as i32 == context_update_tile_id {
                // `*cm->fc = pbi->tile_data[context_update_tile_id].tctx`
                // (decodeframe.c:5489). `txfm_partition` rides the KfFrameContext
                // slot (the tile-local copy is the authoritative adapting one).
                // C then zeroes every CDF counter on the SAVED copy
                // (av1_reset_cdf_symbol_counters, :5492).
                cdfs.txfm_partition = t.txfm_partition;
                let mut fcx = FrameContexts {
                    kf: cdfs,
                    inter: t.inter_cdfs,
                };
                fcx.reset_cdf_counters();
                saved = Some(Box::new(fcx));
            }
        }
        let mut out = t.into_decode();
        out.saved_ctx = saved;
        out
    }

    /// Decode the tiles of an INTER frame (single reference, the walking-skeleton
    /// envelope — see [`TileKf::decode_block_inter`]). Mirrors
    /// [`decode_frame_tiles_kf`] but drives the inter mode-info + motion-
    /// compensation path via `t.inter`. `primary_ref = NONE`, so the shared
    /// [`KfFrameContext`] (partition/skip CDFs) loads defaults exactly like a KEY
    /// frame; the inter-specific CDFs are built inline per block from the default
    /// tables.
    pub fn decode_frame_tiles_inter(
        tiles: &[TileBytesKf],
        cfg: &KfTileConfig,
        inter: &InterFrameCfg,
        recon_init: u16,
        base_ctx: Option<&FrameContexts>,
        context_update_tile_id: i32,
        stop: Option<&dyn enough::Stop>,
    ) -> KfTileDecode {
        with_stop_pulse(stop, |pulse| {
            decode_frame_tiles_inter_pulse(
                tiles,
                cfg,
                inter,
                recon_init,
                base_ctx,
                context_update_tile_id,
                pulse,
            )
        })
    }

    /// [`decode_frame_tiles_inter`] with a cooperative [`how_far::Pulse`] token.
    pub fn decode_frame_tiles_inter_pulse(
        tiles: &[TileBytesKf],
        cfg: &KfTileConfig,
        inter: &InterFrameCfg,
        recon_init: u16,
        base_ctx: Option<&FrameContexts>,
        context_update_tile_id: i32,
        pulse: Option<&dyn how_far::Pulse>,
    ) -> KfTileDecode {
        use how_far::prelude::*;
        assert!(!tiles.is_empty(), "at least one tile");
        let mut t = TileKf::new(cfg, recon_init);
        t.inter = Some(*inter);
        if let Some(b) = base_ctx {
            t.base_inter_cdfs = b.inter;
            t.base_txfm_partition = b.kf.txfm_partition;
        }
        let mut saved: Option<Box<FrameContexts>> = None;
        for (tile_idx, tb) in tiles.iter().enumerate() {
            if let Err(r) = pulse.check() {
                t.cancelled = Some(r);
                break;
            }
            let mut dec = OdEcDec::new(tb.bytes);
            dec.allow_update_cdf = !cfg.disable_cdf_update;
            let mut cdfs = match base_ctx {
                Some(b) => b.kf.clone(),
                None => KfFrameContext::default_for_qindex(cfg.base_qindex),
            };
            t.start_tile(tb.bounds);
            t.decode_one_tile(&mut dec, &mut cdfs, pulse);
            if tile_idx as i32 == context_update_tile_id {
                cdfs.txfm_partition = t.txfm_partition;
                let mut fcx = FrameContexts {
                    kf: cdfs,
                    inter: t.inter_cdfs,
                };
                fcx.reset_cdf_counters();
                saved = Some(Box::new(fcx));
            }
        }
        let mut out = t.into_decode();
        out.saved_ctx = saved;
        out
    }
} // mod tile_drivers

#[cfg(test)]
mod geometry_agreement {
    //! These `common_data.h` geometry tables are hand transcriptions that also
    //! exist in other modules of this port (block_size_wide alone has 6 copies). A single wrong entry does
    //! not crash and does not fail a build — it silently produces a wrong-sized
    //! block, transform or context in THIS module's code paths only. Pin the
    //! copy to the port's one derivation, `aom_dsp::blocksize`, which is itself
    //! structurally checked against the `enums.h` construction rule.

    #[test]
    fn matches_the_ports_single_derivation() {
        aom_dsp::assert_geometry_agrees!(
            super::BLOCK_SIZE_WIDE => aom_dsp::blocksize::BLOCK_SIZE_WIDE,
            super::BLOCK_SIZE_HIGH => aom_dsp::blocksize::BLOCK_SIZE_HIGH,
            super::MI_SIZE_WIDE => aom_dsp::blocksize::MI_SIZE_WIDE,
            super::MI_SIZE_HIGH => aom_dsp::blocksize::MI_SIZE_HIGH,
            super::TX_SIZE_WIDE => aom_dsp::blocksize::TX_SIZE_WIDE,
            super::TX_SIZE_HIGH => aom_dsp::blocksize::TX_SIZE_HIGH,
            super::TX_SIZE_WIDE_UNIT => aom_dsp::blocksize::TX_SIZE_WIDE_UNIT,
            super::TX_SIZE_HIGH_UNIT => aom_dsp::blocksize::TX_SIZE_HIGH_UNIT,
            super::MAX_TXSIZE_RECT_LOOKUP => aom_dsp::blocksize::MAX_TXSIZE_RECT_LOOKUP,
            super::SUB_TX_SIZE_MAP => aom_dsp::blocksize::SUB_TX_SIZE_MAP,
        );
    }
}
