//! The pack stage: `OUTPUT_ENABLED` — walk a *picked* partition tree
//! ([`crate::partition_pick::rd_pick_partition_real`]'s winner) a second
//! time, this time driving a real entropy coder, to emit partition symbols,
//! per-leaf KEY-frame mode-info, and per-leaf coefficient bytes. This is the
//! SB/tile-walk composition + coefficient-write half of the encoder gate's
//! "compose the per-SB partition RDO across a whole frame" chunk.
//!
//! Mirrors libaom's actual architecture: `av1_rd_pick_partition` (the
//! DRY_RUN search, decides `pc_tree`) is followed by a **separate**
//! `encode_sb(cpi, td, tile_data, tp, mi_row, mi_col, OUTPUT_ENABLED, bsize,
//! pc_tree, NULL)` call (`av1/encoder/partition_search.c:2073/5133/5458/
//! 5545/6433`) that is the one true real encode. This module's [`pack_sb`]
//! IS that second call; [`pack_tile`] is the per-SB-row/col loop
//! (`av1/encoder/encodeframe.c`'s `encode_sb_row`) that calls search then
//! pack for every superblock in raster order.
//!
//! # Coefficient payload: retained-output replay, with re-encode as fallback
//!
//! C's `write_modes_b` reads `cb_coef_buff` — the coefficient buffer the
//! OUTPUT_ENABLED encode already filled — and never re-encodes a leaf at
//! pack time. This module mirrors that: the pick's output-enabled winner
//! walk ([`crate::encode_sb::encode_sb_dry`] via `finish_leaf_out`, and
//! [`crate::partition_pick::nonrd_leaf_pick_and_encode`]) retains each
//! ordinary intra leaf's [`crate::encode_sb::LeafEncodeOut`] on
//! [`crate::encode_sb::LeafWinner::replay`], and [`pack_leaf`]'s replay arm
//! writes those retained txbs instead of re-running predict/transform/
//! quantize/trellis — measured at ~44% of the speed-9 encode cell when it
//! still re-encoded. The replay arm DOES re-run
//! [`crate::encode_sb::stamp_leaf_ctx`] — the encode's persistent-context
//! steps (the tokenize `(txb_skip_ctx, dc_sign_ctx)` derive + edge-clipped
//! `cul` stamps + `set_txfm_ctxs`) — on THIS pass's [`TileCtxState`], so the
//! ctx state evolves exactly as a re-encode would leave it, and the cached
//! ctx pairs come out recomputed-identical.
//!
//! The retained encode is byte-identical to what a re-run would produce:
//! [`crate::encode_intra::encode_intra_block_plane_y`]/`_uv`'s only
//! `dry_run_output_enabled`-gated behavior is [`crate::encode_intra::is_trellis_used`]'s
//! `FinalPassTrellisOpt` check (`encodemb.h`), and the pick walk that filled
//! `replay` ran with `output_enabled = true` already — same flag, same
//! winner, same starting context state ⇒ same qcoeff/eob/tx_type/dqcoeff.
//!
//! `replay` is `None` — and [`pack_leaf`] falls back to re-running
//! [`crate::encode_sb::encode_b_intra_dry`] — for leaf classes whose pack
//! side effects differ from the ordinary-intra ctx walk: inter leaves and
//! intrabc leaves (both early-return arms of `encode_b_intra_dry` stamp
//! reset-to-zero contexts instead). Any tree built without the retaining
//! walks (tests, future pick paths) likewise re-encodes; a re-encoded
//! ordinary-intra leaf is stored back into `replay` so a SECOND pack pass
//! over the same tree (phase-2 `pack_tile_from_trees_lr`) still replays.
//!
//! Both search and pack walks visit the SAME winning leaves in the SAME
//! order starting from the SAME zeroed initial tile state (search's own
//! `av1_save_context`/`av1_restore_context` rollback ensures only the
//! winning subtree's contribution survives in its context arrays by the
//! time [`crate::partition_pick::rd_pick_partition_real`] returns) — so the
//! two independently-progressing [`TileCtxState`] instances ([`pack_tile`]
//! keeps one for search, one for pack) stay in lockstep across the whole
//! tile without needing to snapshot/restore between them.
//!
//! # Scope
//!
//! Matches [`crate::partition_pick::rd_pick_partition_real`]'s envelope. `cdef_bits
//! = 0` models `enable_cdef = 0` (the CDEF-strength literal is zero-width, so
//! `write_literal` is a no-op regardless of the value passed — matches the
//! frame-header `cdef_bits` derivation when the search never finds more than one
//! strength, which is what "off" collapses to).
//!
//! **ENVELOPE NOTE, corrected 2026-08-03.** This paragraph used to end:
//! *"`NONE`/`SPLIT`/`HORZ`/`VERT` (4 of 10 partition types), KEY intra, interior SBs,
//! `sb_size <= 64`, no segmentation, no delta-q/delta-lf, no palette,
//! `allow_intrabc = false` … MISSING (mechanical extensions once needed): AB/4-way
//! partition shapes, segmentation-driven per-block qindex, delta-q/delta-lf
//! signaling, palette, intrabc, SB128, multi-tile."* **Most of that MISSING list has
//! landed and is byte-gated** — all 10 partition types incl. AB and 4-way
//! (`PARTITION_HORZ_A` at `:98` and friends), frame-edge/partial SBs (KB-13, KB-23),
//! per-SB delta-q ([`PackCfg::delta_q_present`]) and delta-lf, palette, IntraBC
//! (`use_intrabc` + DV diff), SB128 (`crates/aom-bench/tests/sb128_e2e.rs`) and
//! multi-tile (`encoder_gate_multitile`, KB-31). See PARITY.md section A for the
//! gate per feature. What this module genuinely does NOT do is INTER-frame mode
//! info — that is [`crate::inter_pack`], an early skeleton.
//!
//! The lesson is playbook §9's: a MISSING list is a snapshot of one envelope, and
//! this one outlived its envelope by weeks. If you extend it, date it.

use crate::encode_intra::TxbEncode;
use crate::encode_sb::{LeafWinner, SbEncodeEnv, SbTree, TileCtxState, encode_b_intra_dry};
use crate::intra_uv_rd::{av1_get_tx_size_uv, is_chroma_reference};
use crate::partition::{PartRdStats, split_subsize};
use crate::partition_pick::{ModeGrid, PickFrameCfg, rd_pick_partition_real};
use crate::tx_search::{MI_SIZE_HIGH_B, MI_SIZE_WIDE_B, TXS_H, TXS_W};

/// `ROUND_POWER_OF_TWO(value, n)` for the chroma-subsampling scale (n = ss ∈
/// {0, 1}): `n == 0` is the identity (4:4:4 / the luma plane), `n == 1` is
/// `(value + 1) >> 1` (the 2:1 chroma bound). Matches the C macro on the only
/// values the mu-64 chroma bounds pass it.
#[inline]
fn round_pow2(value: usize, n: usize) -> usize {
    if n == 0 {
        value
    } else {
        (value + (1 << (n - 1))) >> n
    }
}
use aom_dsp::entropy::enc::OdEcEnc;
use aom_dsp::entropy::lr::{
    LrFrameConfig, LrRefState, LrUnitInfo, RESTORE_NONE as LR_RESTORE_NONE, lr_corners_in_sb,
    write_lr_unit,
};
use aom_dsp::entropy::partition::{
    KfBlockState, KfFrameContext, MbModeInfoKf, MiNbrKf, PaletteNbrKf, allow_palette,
    bsize_to_max_depth, bsize_to_tx_size_cat, encode_color_map_tokens, get_partition_subsize,
    get_tx_size_context, is_cfl_allowed, partition_cdf_length, partition_plane_context,
    tx_size_to_depth, update_ext_partition_context, write_mb_modes_kf_fc, write_partition,
    write_selected_tx_size,
};
use aom_dsp::intra::cfl::CflCtx;
use aom_dsp::txb::{ext_tx_derive, write_coeffs_txb_full};

/// `PARTITION_NONE`/`HORZ`/`VERT`/`SPLIT` C values (matches
/// [`crate::encode_sb`]'s private copies — duplicated here since they're not
/// exported).
const PARTITION_NONE: i32 = 0;
const PARTITION_HORZ: i32 = 1;
const PARTITION_VERT: i32 = 2;
const PARTITION_SPLIT: i32 = 3;
const PARTITION_HORZ_A: i32 = 4;
const PARTITION_HORZ_B: i32 = 5;
const PARTITION_VERT_A: i32 = 6;
const PARTITION_VERT_B: i32 = 7;
const PARTITION_HORZ_4: i32 = 8;
const PARTITION_VERT_4: i32 = 9;

/// `DEFAULT_DELTA_LF_RES` (av1/common/enums.h:505) — the `--delta-lf-mode=1`
/// per-SB delta-lf grid resolution.
const DELTA_LF_RES: i32 = 2;
/// `MAX_LOOP_FILTER` (av1/common/av1_loopfilter.h:27) — the delta-lf clamp.
const MAX_LOOP_FILTER: i32 = 63;

/// Frame-level pack-stage constants beyond what [`SbEncodeEnv`] already
/// carries for the residual recompute.
#[derive(Clone, Copy, Debug)]
pub struct PackCfg {
    /// `seq_params->enable_filter_intra` — threaded to
    /// [`write_mb_modes_kf_fc`] and MUST equal the value
    /// [`PickFrameCfg::enable_filter_intra`] used during the search (same
    /// seq-header flag).
    pub enable_filter_intra: bool,
    /// `cm->features.tx_mode == TX_MODE_SELECT` (speed-0 default: true —
    /// `tx_search.rs`'s `tx_mode_is_select` doc: "speed-0 all-intra: true").
    pub tx_mode_is_select: bool,
    /// The frame's `av1_write_tx_type` gate (`bitstream.c:815-819`):
    /// `((!seg.enabled && base_qindex > 0) || (seg.enabled &&
    /// qindex[segment_id] > 0)) && !skip_txfm && !seg_skip`. No
    /// segmentation and `skip_txfm` always 0 in this envelope, so this
    /// reduces to `base_qindex > 0` — a frame constant.
    pub signal_gate: bool,
    /// `!cm->features.disable_cdf_update` — whether symbol writes adapt
    /// their CDFs.
    pub allow_update_cdf: bool,
    /// The frame's `current_base_qindex` init (`quant_params->base_qindex`;
    /// with delta-q off every block's `current_qindex` is this constant).
    pub base_qindex: i32,
    /// `delta_q_info.delta_q_present_flag` — per-SB delta-q signaling
    /// (`--deltaq-mode=6`; requires [`SbEncodeEnv::deltaq`] to derive the
    /// per-SB qindexes). False = the proven envelope, byte-identical.
    pub delta_q_present: bool,
    /// `delta_q_info.delta_q_res` (1/2/4/8) — read only when
    /// `delta_q_present`.
    pub delta_q_res: i32,
    /// `cm->features.allow_screen_content_tools` — gates PALETTE mode per
    /// block (`av1_allow_palette`, also needs the block's own bsize in
    /// `[BLOCK_8X8, 64x64]`). When true, every eligible DC-predicted block
    /// codes a palette-usage flag (this envelope never uses palette, so the
    /// flag is always the `no-palette` symbol) — the decoder unconditionally
    /// reads it, so omitting it desyncs the whole tile-group. MUST equal the
    /// value the real frame header carries.
    pub allow_screen_content_tools: bool,
    /// The frame header's `allow_intrabc` bit — when true, every KEY block
    /// codes a `use_intrabc` flag (and its DV when set), exactly as the decoder
    /// reads it. MUST equal the value the real frame header carries.
    pub allow_intrabc: bool,
    /// The SEARCH-time `allow_intrabc` (the screen detector's decision,
    /// `screen_detect`). KB-41 root #8: C's `update_stats` adapts
    /// `fc->intrabc_cdf` for every block of the encode pass whenever
    /// `av1_allow_intrabc(cm)` held DURING the search — and the per-SB cost
    /// refresh reads that adapted tile ctx — even when the frame header is
    /// later flipped to 0 (no block used IntraBC) and the bitstream writer
    /// never codes the flag. So when `allow_intrabc` (final) is false but this
    /// is true, the pack adapts `kf.intrabc` with the `use_intrabc = 0` symbol
    /// it did NOT write, keeping the search costs on C's trajectory
    /// (`intrabc_cost[0]` 51 → 9 by the second SB row on 128x128 cq19 cpu4).
    pub search_allow_intrabc: bool,
    /// KB-41 root #12: the SEARCH-time `tx_mode_search_type == TX_MODE_SELECT`
    /// gate of `update_stats`' tx-size adaptation (partition_search.c:510) —
    /// `select_tx_mode(tx_size_search_methods[level][DEFAULT_EVAL])`:
    /// `!coded_lossless && (enable_tx_size_search || rt_sf.use_nonrd_pick_mode)`
    /// (level 3 = USE_LARGESTALL only under `--enable-tx-size-search=0` on a
    /// non-nonrd frame, speed_features.c:2726-2729). Independent of
    /// `tx_mode_is_select`, which is the FINAL header mode after the
    /// `txb_split_count == 0` flip (encodeframe.c:2797). Drives
    /// `TileCtxState::search_tx_size`.
    pub search_tx_mode_is_select: bool,
}

/// Per-64x64-unit CDEF signalling inputs for a CDEF-enabled pack walk —
/// the mi-grid facts C's `write_cdef` reads (`cm->cdef_info.cdef_bits` +
/// the `mbmi->cdef_strength` the search stamped at each unit's top-left
/// mi, `bitstream.c:880-919`). Absent (`None` on [`MiNbrGrid::cdef`]) for
/// the CDEF-off envelope, where the strength literal is zero-width.
#[derive(Clone, Debug)]
pub struct CdefPackState {
    /// `cdef_info.cdef_bits` — the strength-literal width (0..=3).
    pub cdef_bits: u32,
    /// Per-64x64-unit strength index, `nvfb x nhfb` raster
    /// ([`crate::pickcdef::CdefSearchResult::unit_strength`]). Units the
    /// search never stamped hold 0 and are never written (all their blocks
    /// are skip).
    pub unit_strength: Vec<i32>,
    /// Units per row (`nhfb`).
    pub nhfb: i32,
}

/// Per-MI-position neighbour tracking for [`write_mb_modes_kf_fc`]'s
/// `above`/`left: Option<MiNbrKf>` — the same shape/reset discipline as
/// [`TileCtxState`]'s other above/left arrays (above indexed by absolute
/// `mi_col`, zeroed once per tile; left indexed by `mi_row & 31`, zeroed at
/// each SB row) — plus the frame-constant CDEF signalling inputs (also
/// per-tile pack-walk state; `None` = CDEF off).
pub struct MiNbrGrid {
    above: Vec<Option<MiNbrKf>>,
    left: [Option<MiNbrKf>; 32],
    /// CDEF signalling inputs for [`pack_leaf`]'s `write_cdef` path.
    pub cdef: Option<CdefPackState>,
    /// The palette twin (`xd->above_mbmi->palette_mode_info` projection),
    /// stamped alongside `above`/`left` per PACKED leaf — the write-side
    /// colour-cache (`av1_get_palette_cache` inside `write_palette_mode_info`)
    /// and UV-flag context inputs. `None` = neighbour absent OR palette-free
    /// (both read as size 0 / no colours).
    pal_above: Vec<Option<PaletteNbrKf>>,
    pal_left: [Option<PaletteNbrKf>; 32],
    frame_motion: Option<([i8; 8], Vec<aom_dsp::entropy::motion_field::MvRefCell>)>,
}

impl MiNbrGrid {
    /// All-absent neighbours (tile start: `av1_zero_above_context`'s
    /// mode-info analogue — no MI has been coded yet). CDEF off.
    pub fn zeroed(mi_cols: usize) -> Self {
        MiNbrGrid {
            above: vec![None; mi_cols],
            left: [None; 32],
            cdef: None,
            pal_above: vec![None; mi_cols],
            pal_left: [None; 32],
            frame_motion: None,
        }
    }
    /// `av1_zero_left_context`'s mode-info analogue: called at each SB row
    /// start.
    pub fn zero_left(&mut self) {
        self.left = [None; 32];
        self.pal_left = [None; 32];
    }
    #[allow(clippy::too_many_arguments)]
    fn stamp(
        &mut self,
        mi_row: i32,
        mi_col: i32,
        mi_w: usize,
        mi_h: usize,
        mi_cols: i32,
        mi_rows: i32,
        nbr: MiNbrKf,
        pal: Option<PaletteNbrKf>,
    ) {
        let a0 = mi_col as usize;
        // C clips the mode-info write to x_mis/y_mis (av1_update_state,
        // encodeframe_utils.c:353): a partial edge block writes only its
        // in-frame mi cells, leaving off-frame neighbour slots untouched.
        let x_mis = mi_w.min((mi_cols - mi_col).max(0) as usize);
        let y_mis = mi_h.min((mi_rows - mi_row).max(0) as usize);
        for x in self.above[a0..a0 + x_mis].iter_mut() {
            *x = Some(nbr);
        }
        for x in self.pal_above[a0..a0 + x_mis].iter_mut() {
            *x = pal;
        }
        let l0 = (mi_row & 31) as usize;
        for x in self.left[l0..l0 + y_mis].iter_mut() {
            *x = Some(nbr);
        }
        for x in self.pal_left[l0..l0 + y_mis].iter_mut() {
            *x = pal;
        }
    }
}

/// A frame-constant [`KfBlockState`] (segmentation/palette/intrabc/delta-q
/// all off, matching [`rd_pick_partition_real`]'s stated envelope) — the
/// per-leaf fields (`mi_row`/`mi_col`/`bsize`/`is_chroma_ref`/`cfl_allowed`/
/// `has_above`/`has_left`) are overwritten by [`pack_leaf`] every call; the
/// mutable carries (`cdef_transmitted`/`current_base_qindex`/`xd_delta_lf*`)
/// self-reset at each SB's upper-left position (`write_cdef`'s own
/// `mi_row/col & sb_mask == 0` check) so one instance can be reused for the
/// whole tile.
pub fn kf_block_state(cfg: &PackCfg, env: &SbEncodeEnv, mib_size: i32) -> KfBlockState {
    KfBlockState {
        segid_preskip: false,
        seg_enabled: false,
        update_map: false,
        seg_pred: 0,
        seg_cdf_num: 0,
        last_active_segid: 0,
        seg_skip_feature: [false; 8],
        mi_row: 0,
        mi_col: 0,
        mib_size,
        sb_size: env.sb_size,
        bsize: env.sb_size,
        coded_lossless: env.lossless,
        allow_intrabc: cfg.allow_intrabc,
        cdef_bits: 0,
        dq_present: cfg.delta_q_present,
        // `--delta-lf-mode=1`: delta-lf rides on the delta-q framework
        // (`env.deltaq` Some => a firing delta-q mode). `delta_lf_res =
        // DEFAULT_DELTA_LF_RES` (2), `delta_lf_multi = DEFAULT_DELTA_LF_MULTI`
        // (0/single). encodeframe.c:2321-2324.
        dlf_present: env.deltaq.is_some_and(|d| d.delta_lf_present),
        dlf_multi: false,
        num_planes: if env.monochrome { 1 } else { 3 },
        dq_res: cfg.delta_q_res,
        dlf_res: if env.deltaq.is_some_and(|d| d.delta_lf_present) {
            DELTA_LF_RES
        } else {
            0
        },
        monochrome: env.monochrome,
        is_chroma_ref: true,
        cfl_allowed: false,
        allow_palette: false,
        bit_depth: i32::from(env.bd),
        filter_allowed: false,
        mb_to_top_edge: 0,
        has_above: false,
        has_left: false,
        cdef_transmitted: [false; 4],
        current_base_qindex: cfg.base_qindex,
        xd_delta_lf: [0; 4],
        xd_delta_lf_from_base: 0,
    }
}

fn write_inter_delta_q(
    enc: &mut OdEcEnc,
    kf: &mut KfFrameContext,
    kfs: &mut KfBlockState,
    (mi_row, mi_col): (i32, i32),
    bsize: usize,
    skip: i32,
    qindex: i32,
) {
    let sb_mask = kfs.mib_size - 1;
    if kfs.dq_present && (bsize != kfs.sb_size || skip == 0) && (mi_row | mi_col) & sb_mask == 0 {
        let delta = (qindex - kfs.current_base_qindex) / kfs.dq_res;
        aom_dsp::entropy::partition::write_delta_qindex(enc, &mut kf.delta_q, delta);
        kfs.current_base_qindex = qindex;
    }
}

/// Pack (`OUTPUT_ENABLED`) one `PARTITION_NONE`/rect leaf: mode-info, the
/// luma tx-size symbol (if signaled), then every coded plane's coefficient
/// bytes — libaom's exact `write_modes_b` order (`write_mbmi_b` -> [palette,
/// excluded] -> tx_size -> `write_tokens_b`, `bitstream.c:1516-1567`).
#[allow(clippy::too_many_arguments)]
pub fn pack_leaf(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    cfg: &PackCfg,
    kf: &mut KfFrameContext,
    kfs: &mut KfBlockState,
    tile: &mut TileCtxState,
    nbr: &mut MiNbrGrid,
    grid: &crate::partition_pick::ModeGrid,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    cfl: &mut CflCtx,
    winner: &mut LeafWinner,
    mi_row: i32,
    mi_col: i32,
    partition: usize,
    sb_current_qindex: i32,
    mut inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
) {
    let bsize = winner.bsize;
    let mi_w = MI_SIZE_WIDE_B[bsize];
    let mi_h = MI_SIZE_HIGH_B[bsize];
    if let Some((side, cells)) = &mut nbr.frame_motion {
        aom_dsp::entropy::motion_field::store_frame_mvs(
            cells,
            env.mi_cols,
            (mi_row, mi_col),
            (
                (mi_h as i32).min(env.mi_rows - mi_row),
                (mi_w as i32).min(env.mi_cols - mi_col),
            ),
            [i32::from(winner.ref_frame0), i32::from(winner.ref_frame1)],
            [
                (winner.mv_row, winner.mv_col),
                winner.second_mv().unwrap_or_default(),
            ],
            side,
        );
    }
    let is_chroma_ref = is_chroma_reference(mi_row, mi_col, bsize, env.ss_x, env.ss_y);
    // Content census (`aom_dsp::census`) — no-op without the `census` feature,
    // and the whole block folds away with it (`census::enabled()` is a `const
    // fn` over `cfg!`), so a shipped build constructs no `Leaf`.
    //
    // Taken HERE, at the writer, so every field is the coding DECISION rather
    // than a search visit: `rd_pick_partition_real` visits many shapes per
    // leaf. This is where filter-intra, both palettes, intraBC and the UV mode
    // (hence CFL) become countable at all — see `aom_dsp::census` for why
    // whole tool families were invisible before.
    if aom_dsp::census::enabled() {
        aom_dsp::census::note_coded_leaf(&aom_dsp::census::Leaf {
            bsize,
            y_mode: winner.mode,
            angle_delta_y: winner.angle_delta_y,
            uv_mode: winner.uv_mode,
            angle_delta_uv: winner.angle_delta_uv,
            tx_size: winner.tx_size,
            use_filter_intra: winner.use_filter_intra,
            filter_intra_mode: winner.filter_intra_mode,
            palette_y_size: winner.palette_y.as_ref().map_or(0, |p| p.size),
            palette_uv_size: winner.palette_uv.as_ref().map_or(0, |p| p.size),
            use_intrabc: winner.use_intrabc,
            skip_txfm: winner.skip_txfm,
            is_inter: winner.is_inter,
            chroma_ref: is_chroma_ref,
        });
    }
    let cfl_allowed = is_cfl_allowed(bsize, env.lossless, env.ss_x, env.ss_y);
    let has_above = mi_row > env.tile_row_start;
    let has_left = mi_col > env.tile_col_start;
    // reference the SEARCH coded the delta against? A mismatch means the
    // decoder reconstructs a different DV than the winner's.

    if aom_dsp::trace_on!(aom_dsp::trace::Trace::Pack) {
        aom_dsp::trace_out!(
            "[pk] mi({mi_row},{mi_col}) bs={bsize} part={partition} ibc={} skip={} \
             dv=({},{}) ref=({},{}) txsize={} mode={} fi={}/{}",
            winner.use_intrabc,
            winner.skip_txfm,
            winner.dv_row,
            winner.dv_col,
            winner.dv_ref_row,
            winner.dv_ref_col,
            winner.tx_size,
            winner.mode,
            winner.use_filter_intra as u8,
            winner.filter_intra_mode
        );
    }
    // ---- 1. write_mbmi_b: mode-info (write_mb_modes_kf_fc). ----
    let above_nbr = nbr.above[mi_col as usize];
    let left_nbr = nbr.left[(mi_row & 31) as usize];
    // write_cdef reads the strength stamped at the CDEF unit's FIRST mi
    // (bitstream.c:909-915: `mi_grid_base[mi_row & ~(cdef_size-1),
    // mi_col & ~..]->cdef_strength`) — the per-unit grid lookup below IS
    // that read (a 64x64 unit = 16 mi; `>> 4` == `& !15` then unit index).
    // 0 when CDEF is off: the literal is zero-width there, never coded.
    let cdef_strength = nbr.cdef.as_ref().map_or(0, |c| {
        c.unit_strength[((mi_row >> 4) * c.nhfb + (mi_col >> 4)) as usize]
    });
    // The winner's palette projection (Y + UV halves) — feeds the mode-info
    // syntax AND the neighbour stamp.
    let mut palette_size = [0i32; 2];
    let mut palette_colors = [0u16; 24];
    if let Some(p) = &winner.palette_y {
        palette_size[0] = p.size as i32;
        palette_colors[..p.size].copy_from_slice(&p.colors[..p.size]);
    }
    if let Some(p) = &winner.palette_uv {
        palette_size[1] = p.size as i32;
        palette_colors[8..8 + p.size].copy_from_slice(&p.colors_u[..p.size]);
        palette_colors[16..16 + p.size].copy_from_slice(&p.colors_v[..p.size]);
    }
    if aom_dsp::trace_on!(aom_dsp::trace::Trace::Pack)
        && (winner.palette_y.is_some() || winner.palette_uv.is_some())
    {
        aom_dsp::trace_out!(
            "[pkpal] mi({mi_row},{mi_col}) n={} y={:?} wy={:?}",
            palette_size[0],
            &palette_colors[..palette_size[0].max(0) as usize],
            winner
                .palette_y
                .as_ref()
                .map(|p| (p.size, p.colors.to_vec()))
        );
    }
    // `--delta-lf-mode=1` per-SB delta-lf (setup_delta_q, encodeframe.c:380-383):
    // `delta_lf_from_base = ((delta_qindex/4 + res/2) & ~(res-1))` clamped to
    // [-MAX_LOOP_FILTER, MAX_LOOP_FILTER], where `delta_qindex = current_qindex
    // - FRAME base_qindex`. Every leaf in an SB derives the same value (shared
    // SB qindex); only the SB-root leaf actually codes it (super_block_upper_left
    // gate in write_delta_q_params_sb). `delta_lf[lf_id]` mirrors it (multi off).
    let delta_lf_val = if env.deltaq.is_some_and(|d| d.delta_lf_present) {
        let delta_qindex = sb_current_qindex - cfg.base_qindex;
        let lfmask = !(DELTA_LF_RES - 1);
        let dlf = (delta_qindex / 4 + DELTA_LF_RES / 2) & lfmask;
        dlf.clamp(-MAX_LOOP_FILTER, MAX_LOOP_FILTER)
    } else {
        0
    };
    // ---- 1 (INTER frame): `pack_inter_mode_mvs` (bitstream.c:1092) reduced
    //      skip → CDEF → inter prediction fields → coefficients. ----
    let compound_skip = winner.skip_mode_second_mv.is_some();
    if let Some(cdf) = inter_cdfs.as_deref_mut()
        && cdf.signal_skip_mode
        && crate::inter_rd::skip_mode::is_signaled_at_size(bsize)
    {
        let context = usize::from(has_above && grid.dv_at(mi_row - 1, mi_col).skip_mode)
            + usize::from(has_left && grid.dv_at(mi_row, mi_col - 1).skip_mode);
        aom_dsp::entropy::cdf::write_symbol(
            enc,
            i32::from(compound_skip),
            &mut cdf.skip_mode[context],
            2,
        );
    }
    if winner.is_inter {
        let inter_cdfs = inter_cdfs.expect("an inter leaf needs the frame's inter CDF set");
        debug_assert!(!kfs.dlf_present);
        // Contexts derived from the search's fully-stamped DV grid — the same
        // reads `leaf_pick_sb_modes` used (above/left target already-coded
        // positions, whose stamps are final by pack time), so search and pack
        // price/code on identical CDF rows.
        let above_dv = has_above.then(|| grid.dv_at(mi_row - 1, mi_col));
        let left_dv = has_left.then(|| grid.dv_at(mi_row, mi_col - 1));
        let nbr_is_inter = |d: &Option<crate::intrabc_search::DvCell>| {
            d.as_ref()
                .is_some_and(|d| d.use_intrabc || d.ref_frame0 > 0)
        };
        let skip_ctx = above_dv.as_ref().map_or(0, |d| usize::from(d.skip_txfm))
            + left_dv.as_ref().map_or(0, |d| usize::from(d.skip_txfm));
        let intra_inter_ctx = aom_dsp::entropy::partition::get_intra_inter_context(
            has_above,
            nbr_is_inter(&above_dv),
            has_left,
            nbr_is_inter(&left_dv),
        );
        let rc = aom_dsp::entropy::partition::collect_neighbors_ref_counts(
            has_above,
            above_dv.as_ref().is_some_and(|d| d.use_intrabc),
            above_dv.as_ref().map_or(0, |d| i32::from(d.ref_frame0)),
            above_dv.as_ref().map_or(-1, |d| i32::from(d.ref_frame1)),
            has_left,
            left_dv.as_ref().is_some_and(|d| d.use_intrabc),
            left_dv.as_ref().map_or(0, |d| i32::from(d.ref_frame0)),
            left_dv.as_ref().map_or(-1, |d| i32::from(d.ref_frame1)),
        );
        let single_ref = crate::inter_costs::SingleRefCtx::from_neighbor_ref_counts(&rc);
        let signal_tx = cfg.tx_mode_is_select && bsize > 0 && !env.lossless && !winner.skip_txfm;
        let a0 = mi_col as usize;
        let l0 = (mi_row & 31) as usize;
        let mut saved_above = [0u8; 32];
        let mut saved_left = [0u8; 32];
        if signal_tx {
            saved_above[..mi_w].copy_from_slice(&tile.above_tctx[a0..a0 + mi_w]);
            saved_left[..mi_h].copy_from_slice(&tile.left_tctx[l0..l0 + mi_h]);
        }
        // Quantization can turn a coded residual into a skip before mode syntax
        // is written, as in the IntraBC inter transform path.
        let out = encode_b_intra_dry(
            env, tile, recon_y, recon_u, recon_v, cfl, winner, mi_row, mi_col, partition, true,
            true,
        );
        let info = crate::inter_pack::InterLeafSyntax {
            skip_txfm: i32::from(winner.skip_txfm),
            is_inter: 1,
            ref_frame0: winner.ref_frame0,
            inter_mode: winner.inter_mode,
            mode_context: winner.inter_mode_context,
            motion: winner.motion,
        };
        if !compound_skip {
            aom_dsp::entropy::partition::write_skip(
                enc,
                &mut kf.skip[skip_ctx],
                false,
                info.skip_txfm,
            );
        }
        if nbr.cdef.is_some() {
            aom_dsp::entropy::partition::write_cdef(
                enc,
                kfs.coded_lossless,
                kfs.allow_intrabc,
                mi_row,
                mi_col,
                kfs.mib_size,
                kfs.sb_size,
                info.skip_txfm,
                &mut kfs.cdef_transmitted,
                kfs.cdef_bits,
                cdef_strength,
            );
        }
        write_inter_delta_q(
            enc,
            kf,
            kfs,
            (mi_row, mi_col),
            bsize,
            info.skip_txfm,
            sb_current_qindex,
        );
        nbr.stamp(
            mi_row,
            mi_col,
            mi_w,
            mi_h,
            env.mi_cols,
            env.mi_rows,
            MiNbrKf {
                y_mode: winner.mode as i32,
                skip_txfm: i32::from(winner.skip_txfm),
            },
            None,
        );
        if compound_skip {
            return;
        }
        let comp_ctx =
            crate::inter_costs::comp_mode_context(bsize, above_dv.as_ref(), left_dv.as_ref());
        if let Some(compound) = winner.motion_mode.compound {
            crate::inter_pack::write_compound_prediction(
                enc,
                inter_cdfs,
                &info,
                winner.ref_frame1,
                compound.second_delta,
                comp_ctx.expect("compound prediction requires at least 8x8"),
                crate::inter_costs::compound::CompoundRefContexts::new(
                    &rc,
                    above_dv.as_ref(),
                    left_dv.as_ref(),
                ),
                intra_inter_ctx as usize,
            );
            if cfg.allow_update_cdf {
                // The encoder adapts the compound index used by RD even
                // when the sequence omits the index from the bitstream.
                let context = crate::inter_costs::compound::average_context(
                    [winner.ref_frame0, winner.ref_frame1]
                        .map(|r| inter_cdfs.reference_order_offsets[r as usize]),
                    above_dv.as_ref(),
                    left_dv.as_ref(),
                );
                aom_dsp::entropy::cdf::update_cdf(&mut inter_cdfs.compound.average[context], 1, 2);
            }
        } else {
            crate::inter_pack::write_inter_leaf_prediction(
                enc,
                inter_cdfs,
                &crate::inter_pack::InterLeafCtx {
                    skip_ctx,
                    intra_inter_ctx,
                    single_ref,
                },
                &info,
                comp_ctx,
            );
        }
        if inter_cdfs.switchable_motion_mode {
            aom_dsp::entropy::partition::write_motion_mode(
                enc,
                &mut inter_cdfs.obmc[bsize],
                &mut inter_cdfs.motion_mode[bsize],
                i32::from(winner.motion_mode.ceiling),
                winner.motion_mode.symbol(),
            );
        }
        if inter_cdfs.write_interp_filter && !winner.motion_mode.skip_interp_filter {
            let ctx = crate::interp_rd::interp_context(
                above_dv.as_ref(),
                left_dv.as_ref(),
                i32::from(winner.ref_frame0),
                winner.motion_mode.compound.is_some(),
            );
            aom_dsp::entropy::cdf::write_symbol(
                enc,
                i32::from(winner.interp_filter),
                &mut inter_cdfs.switchable_interp[ctx],
                3,
            );
        }
        if !winner.skip_txfm {
            if signal_tx {
                // Re-encode has stamped this block's transform sizes. The
                // writer needs the prior context to code the first root flag.
                let above = &mut tile.above_tctx[a0..a0 + mi_w];
                let left = &mut tile.left_tctx[l0..l0 + mi_h];
                above.copy_from_slice(&saved_above[..mi_w]);
                left.copy_from_slice(&saved_left[..mi_h]);
                let (_, _, mb_to_right, mb_to_bottom) = crate::tx_search::max_block_units(
                    env.mi_cols,
                    env.mi_rows,
                    mi_col,
                    mi_row,
                    mi_w as i32,
                    mi_h as i32,
                    crate::tx_search::BLK_W_B[bsize],
                    crate::tx_search::BLK_H_B[bsize],
                    0,
                    0,
                );
                aom_dsp::entropy::partition::write_inter_txfm_size(
                    enc,
                    &mut kf.txfm_partition,
                    bsize,
                    &winner.inter_tx_size,
                    mb_to_right,
                    mb_to_bottom,
                    above,
                    left,
                    crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[bsize],
                );
            }
            if cfg.allow_update_cdf && out.u.is_some() {
                update_search_chroma_coeffs(tile, kf, env, &out);
            }
            pack_inter_coefficients(
                enc,
                kf,
                cfg,
                env,
                winner,
                &out,
                inter_cdfs.tx_type_counts.as_deref_mut(),
            );
        }
        return;
    }
    // IntraBC COEFF-arm leaves: run the re-encode BEFORE the mode-info write.
    // `av1_encode_sb` re-derives `mbmi->skip_txfm` from the ENCODE-time
    // coefficients (encodemb.c:648-660 — the KB-41 mirror below): a leaf the
    // search coded can re-trellis to all-zero here, flipping skip to 1. C's
    // encode runs ahead of `write_modes_b`, so every syntax element reads the
    // post-encode value; this walk re-encodes inside the pack, so it must run
    // before `info.skip` is sampled and before the txfm-partition write —
    // otherwise the stream carries skip=0 + a vartx quadtree flag + no
    // coefficients, which no conforming decoder can parse (the screen_512
    // leaf at mi(16,86): 50725 writer/reader events agree, then the reader
    // expects txb_skip and the writer emits the next leaf's partition).
    // The encode also stamps the var-tx txfm contexts (`tx_partition_set_contexts`),
    // which on this path `write_tx_size_vartx` owns — restore the slots so its
    // ctx reads still see the above/left neighbours' values. A leaf that
    // flipped to skip KEEPS the encode's skip-arm stamp: neither vartx gate
    // below re-stamps for skip.
    let ibc_pre_out = if winner.use_intrabc {
        let a0 = mi_col as usize;
        let l0 = (mi_row & 31) as usize;
        let saved_above = tile.above_tctx[a0..a0 + mi_w].to_vec();
        let saved_left = tile.left_tctx[l0..l0 + mi_h].to_vec();
        let o = encode_b_intra_dry(
            env, tile, recon_y, recon_u, recon_v, cfl, winner, mi_row, mi_col, partition, true,
            true,
        );
        if !winner.skip_txfm {
            tile.above_tctx[a0..a0 + mi_w].copy_from_slice(&saved_above);
            tile.left_tctx[l0..l0 + mi_h].copy_from_slice(&saved_left);
        }
        Some(o)
    } else {
        None
    };

    let info = MbModeInfoKf {
        segment_id: 0,
        skip: i32::from(winner.skip_txfm),
        cdef_strength,
        current_qindex: sb_current_qindex,
        delta_lf: [delta_lf_val; 4],
        delta_lf_from_base: delta_lf_val,
        use_intrabc: i32::from(winner.use_intrabc),
        // write_intrabc_info signals the diff dv - dv_ref (encode_mv,
        // MV_SUBPEL_NONE); dead (0) for a non-intrabc leaf.
        dv_row: if winner.use_intrabc {
            winner.dv_row - winner.dv_ref_row
        } else {
            0
        },
        dv_col: if winner.use_intrabc {
            winner.dv_col - winner.dv_ref_col
        } else {
            0
        },
        y_mode: winner.mode as i32,
        angle_delta_y: winner.angle_delta_y,
        uv_mode: winner.uv_mode as i32,
        cfl_alpha_idx: winner.cfl_alpha_idx,
        cfl_joint_sign: winner.cfl_alpha_signs,
        angle_delta_uv: winner.angle_delta_uv,
        palette_size,
        palette_colors,
        use_filter_intra: i32::from(winner.use_filter_intra),
        filter_intra_mode: winner.filter_intra_mode as i32,
    };
    kfs.mi_row = mi_row;
    kfs.mi_col = mi_col;
    kfs.bsize = bsize;
    kfs.is_chroma_ref = is_chroma_ref;
    kfs.cfl_allowed = cfl_allowed;
    kfs.has_above = has_above;
    kfs.has_left = has_left;
    // `av1_allow_palette(cm->features.allow_screen_content_tools, bsize)`
    // (blockd.h) — the SAME per-block gate the decoder applies
    // (`aom-decode`'s `decode_block`: `st.allow_palette =
    // av1_allow_palette(...)`). When screen-content tools are on, every
    // DC-predicted block in `[BLOCK_8X8, 64x64]` codes a palette-usage flag;
    // this envelope never uses palette, so `write_mb_modes_kf_fc` emits the
    // `no-palette` symbol, but the flag MUST still be written or the decoder
    // (which reads it unconditionally) desyncs from here to the tile end.
    kfs.allow_palette = allow_palette(cfg.allow_screen_content_tools, bsize);
    // xd->mb_to_top_edge: the palette colour-cache's SB-row gate
    // (av1_get_palette_cache reads `row = -mb_to_top_edge >> 3`).
    kfs.mb_to_top_edge = -((mi_row * 4) * 8);
    // The above/left neighbour palette projections (xd->above_mbmi/left_mbmi),
    // tracked leaf-by-leaf like the y_mode/skip neighbours.
    let above_pal = if has_above {
        nbr.pal_above[mi_col as usize]
    } else {
        None
    };
    let left_pal = if has_left {
        nbr.pal_left[(mi_row & 31) as usize]
    } else {
        None
    };
    // A P-frame intra block codes the same coefficient and prediction tails
    // as KEY after its inter-frame mode prefix.
    if let Some(inter_cdfs) = inter_cdfs.as_deref_mut() {
        debug_assert!(!kfs.dlf_present && !winner.use_intrabc);
        let above_inter = has_above && grid.dv_at(mi_row - 1, mi_col).ref_frame0 > 0;
        let left_inter = has_left && grid.dv_at(mi_row, mi_col - 1).ref_frame0 > 0;
        let skip_ctx = above_nbr.map_or(0, |m| m.skip_txfm) + left_nbr.map_or(0, |m| m.skip_txfm);
        aom_dsp::entropy::partition::write_skip(
            enc,
            &mut kf.skip[skip_ctx as usize],
            false,
            info.skip,
        );
        if nbr.cdef.is_some() {
            aom_dsp::entropy::partition::write_cdef(
                enc,
                kfs.coded_lossless,
                false,
                mi_row,
                mi_col,
                kfs.mib_size,
                kfs.sb_size,
                info.skip,
                &mut kfs.cdef_transmitted,
                kfs.cdef_bits,
                cdef_strength,
            );
        }
        write_inter_delta_q(
            enc,
            kf,
            kfs,
            (mi_row, mi_col),
            bsize,
            info.skip,
            sb_current_qindex,
        );
        let ctx = aom_dsp::entropy::partition::get_intra_inter_context(
            has_above,
            above_inter,
            has_left,
            left_inter,
        );
        aom_dsp::entropy::partition::write_is_inter(
            enc,
            &mut inter_cdfs.intra_inter[ctx as usize],
            false,
            false,
            0,
        );
        let size_group = crate::mode_costs::SIZE_GROUP_LOOKUP[bsize];
        aom_dsp::entropy::partition::write_intra_block_mode_info_fc(
            enc,
            &info,
            kf,
            kfs,
            &mut inter_cdfs.intra_y[size_group],
            cfg.enable_filter_intra,
            has_above,
            has_left,
            above_pal,
            left_pal,
        );
    } else {
        write_mb_modes_kf_fc(
            enc,
            &info,
            kf,
            kfs,
            cfg.enable_filter_intra,
            above_nbr,
            left_nbr,
            above_pal,
            left_pal,
        );
    }
    // KB-41 root #9 (see `TileCtxState::search_palette_y_mode`): C's
    // update_stats adapts the Y-palette flag/size CDFs of the SEARCH ctx only
    // for chroma-reference blocks (av1_sum_intra_stats' early return); the
    // writer above adapted `kf` for every DC block. Mirror update_palette_cdf
    // (encodeframe_utils.c:398-418) into the search shadow.
    // IntraBC winners carry mode == DC too, but C's is_inter_block() routes
    // them past av1_sum_intra_stats entirely, so they never touch the shadow.
    // All three search-ctx shadows below sit behind C's `if
    // (tile_data->allow_update_cdf) update_stats(..)` (partition_search.c:1520
    // / :2164): with `--cdf-update-mode=0` nothing adapts on either side.
    if cfg.allow_update_cdf
        && is_chroma_ref
        && winner.mode == 0
        && !winner.use_intrabc
        && aom_dsp::entropy::partition::allow_palette(cfg.allow_screen_content_tools, bsize)
    {
        let bsize_ctx = aom_dsp::entropy::partition::palette_bsize_ctx(bsize) as usize;
        let mode_ctx = aom_dsp::entropy::partition::palette_mode_ctx(
            above_nbr.is_some(),
            above_pal.map_or(0, |p| p.size[0]),
            left_nbr.is_some(),
            left_pal.map_or(0, |p| p.size[0]),
        ) as usize;
        let n = winner.palette_y.as_ref().map_or(0, |p| p.size as i32);
        aom_dsp::entropy::cdf::update_cdf(
            &mut tile.search_palette_y_mode[bsize_ctx][mode_ctx],
            i32::from(n > 0),
            2,
        );
        if n > 0 {
            aom_dsp::entropy::cdf::update_cdf(
                &mut tile.search_palette_y_size[bsize_ctx],
                n - aom_dsp::entropy::partition::PALETTE_MIN_SIZE,
                aom_dsp::entropy::partition::PALETTE_SIZES,
            );
        }
    }
    // KB-41 root #8 (see `PackCfg::search_allow_intrabc`): the search-time
    // `use_intrabc` adaptation C's update_stats performs even when the final
    // header dropped the flag (the writer above coded nothing for it).
    if cfg.allow_update_cdf && !cfg.allow_intrabc && cfg.search_allow_intrabc {
        debug_assert!(
            !winner.use_intrabc,
            "an IntraBC winner under a final allow_intrabc=0 header"
        );
        aom_dsp::entropy::cdf::update_cdf(&mut kf.intrabc, i32::from(winner.use_intrabc), 2);
    }

    // ---- 1b. palette colour-map tokens (write_modes_b's palette loop,
    //      bitstream.c:1520-1533: after the mode info, before tx_size) —
    //      the wavefront token walk over the VISIBLE rows x cols of the
    //      (block-width-stride) winning map. ----
    if let Some(p) = &winner.palette_y {
        let block_width = 4 * mi_w;
        let bwv = mi_w.min((env.mi_cols - mi_col).max(0) as usize);
        let bhv = mi_h.min((env.mi_rows - mi_row).max(0) as usize);
        encode_color_map_tokens(
            enc,
            p.size as i32,
            block_width,
            &p.color_map,
            bhv * 4,
            bwv * 4,
            &mut kf.palette_y_color_index[p.size - 2],
        );
    }
    if let Some(p) = &winner.palette_uv {
        // Chroma plane dims (av1_get_block_dimensions(bsize, 1)), incl. the
        // sub-8x8 correction.
        let (pw, _ph, rows, cols) = crate::palette_search::chroma_block_dims(
            bsize,
            mi_row,
            mi_col,
            env.mi_rows,
            env.mi_cols,
            env.ss_x,
            env.ss_y,
        );
        encode_color_map_tokens(
            enc,
            p.size as i32,
            pw,
            &p.color_map,
            rows,
            cols,
            &mut kf.palette_uv_color_index[p.size - 2],
        );
    }

    // ---- 2. tx_size symbol (write_selected_tx_size), gated exactly as
    //     write_modes_b's TX_MODE_SELECT branch (bitstream.c:1538-1548); for
    //     intra `is_inter_tx` is always false so that branch collapses to
    //     `tx_mode_is_select && block_signals_txsize(bsize) && !lossless`.
    //     Reads the PRE-block above/left txfm context (before this leaf's
    //     own stamp) -- the stamp itself happens inside encode_b_intra_dry
    //     below (its step 6), unconditionally, matching set_txfm_ctxs being
    //     called with the same args on both branch sides for intra. ----
    // Intrabc leaf: the block is is_inter, so the tx size follows the INTER
    // path. In this port's skip-only intrabc scope the block always chose the
    // skip arm ⇒ no var-tx quadtree symbol and no coeffs (the decoder infers
    // the fallback tx size from tx_mode, frame.rs:1933) — so the whole tx-size
    // symbol + coeff write below is skipped (guarded by `!winner.use_intrabc`
    // here and `!winner.skip_txfm` at the coeff write).
    // Intrabc COEFF arm: `is_inter_tx` is true and `skip_txfm` false, so C
    // takes the var-tx branch (bitstream.c:1542-1552) — the
    // `write_tx_size_vartx` raster over max_tx_size units, which reads AND
    // updates the txfm-partition contexts itself (no `set_txfm_ctxs` here, and
    // the encode walk deliberately skipped its stamp on the OUTPUT path).
    if cfg.tx_mode_is_select
        && bsize > 0
        && !env.lossless
        && winner.use_intrabc
        && !winner.skip_txfm
    {
        let max_tx = crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[bsize];
        let txbh = crate::var_tx::TX_SIZE_HIGH_UNIT[max_tx];
        let txbw = crate::var_tx::TX_SIZE_WIDE_UNIT[max_tx];
        let a0 = mi_col as usize;
        let l0 = (mi_row & 31) as usize;
        let (_, _, mb_to_right, mb_to_bottom) = crate::tx_search::max_block_units(
            env.mi_cols,
            env.mi_rows,
            mi_col,
            mi_row,
            mi_w as i32,
            mi_h as i32,
            crate::tx_search::BLK_W_B[bsize],
            crate::tx_search::BLK_H_B[bsize],
            0,
            0,
        );
        let mut idy = 0usize;
        while idy < mi_h {
            let mut idx = 0usize;
            while idx < mi_w {
                aom_dsp::entropy::partition::write_tx_size_vartx(
                    enc,
                    &mut kf.txfm_partition,
                    bsize,
                    &winner.inter_tx_size,
                    mb_to_right,
                    mb_to_bottom,
                    &mut tile.above_tctx[a0..a0 + mi_w],
                    &mut tile.left_tctx[l0..l0 + mi_h],
                    max_tx,
                    0,
                    idy as i32,
                    idx as i32,
                );
                idx += txbw;
            }
            idy += txbh;
        }
    } else if winner.use_intrabc && !winner.skip_txfm {
        // `write_modes_b`'s ELSE arm (bitstream.c:1554-1556):
        // `set_txfm_ctxs(mbmi->tx_size, xd->width, xd->height, skip_txfm &&
        // is_inter_block(mbmi), xd)`. An intrabc COEFF-arm leaf that does NOT
        // signal its tx size — `block_signals_txsize(bsize)` is false at
        // BLOCK_4X4, or TX_MODE_LARGEST, or lossless — takes it with skip = 0,
        // i.e. the contexts are stamped from the DERIVED tx size, exactly as
        // the decoder's `read_tx_size` else-arm does. Neither of the two arms
        // that normally cover an intrabc leaf reaches this case: the var-tx
        // write above is gated on the same `block_signals_txsize`, and
        // `encode_b_intrabc_coeff` returns before `encode_b_intra_dry`'s step-6
        // stamp (correctly — the var-tx write owns the stamp when it runs). So
        // the txfm-partition context stayed STALE from an earlier block and the
        // NEXT intrabc leaf's `txfm_partition_context` picked a different CDF
        // row than the decoder's — same symbol count, divergent arithmetic
        // range, and a desync a few blocks later (KB-29, the speed-2 cq12 arm:
        // a BLOCK_4X4 intrabc coeff leaf at mi(40,30) left `above_tctx[30]` at
        // 8 where every conforming decoder derives 4).
        let ts = if bsize > 0 {
            aom_dsp::entropy::partition::tx_size_from_tx_mode(
                bsize,
                if cfg.tx_mode_is_select {
                    aom_dsp::entropy::partition::TxMode::Select
                } else {
                    aom_dsp::entropy::partition::TxMode::Largest
                },
            )
        } else {
            crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[bsize]
        };
        let a0 = mi_col as usize;
        let l0 = (mi_row & 31) as usize;
        tile.above_tctx[a0..a0 + mi_w].fill(TXS_W[ts] as u8);
        tile.left_tctx[l0..l0 + mi_h].fill(TXS_H[ts] as u8);
    }

    if (cfg.tx_mode_is_select || cfg.search_tx_mode_is_select)
        && bsize > 0
        && !env.lossless
        && !winner.use_intrabc
    {
        let a0 = mi_col as usize;
        let l0 = (mi_row & 31) as usize;
        // get_tx_size_context's INTER-neighbour override (blockd.h): an
        // `is_inter_block` neighbour (KEY frame: intrabc) substitutes its
        // BLOCK dims for its txfm-context byte — same override as the
        // search side (partition_pick.rs) and the decoder (read_tx_size).
        // `dv_at` is the default (`use_intrabc=false`) on non-screen frames.
        let is_inter_nbr = |d: &crate::intrabc_search::DvCell| d.use_intrabc || d.ref_frame0 > 0;
        let above_inter_bsize = has_above
            .then(|| grid.dv_at(mi_row - 1, mi_col))
            .filter(is_inter_nbr)
            .map(|d| d.bsize as usize);
        let left_inter_bsize = has_left
            .then(|| grid.dv_at(mi_row, mi_col - 1))
            .filter(is_inter_nbr)
            .map(|d| d.bsize as usize);
        let ctx = get_tx_size_context(
            bsize,
            tile.above_tctx[a0],
            tile.left_tctx[l0],
            has_above,
            has_left,
            above_inter_bsize,
            left_inter_bsize,
        );
        let cat = bsize_to_tx_size_cat(bsize) as usize;
        let depth = tx_size_to_depth(winner.tx_size, bsize);
        let max_depths = bsize_to_max_depth(bsize);
        if cfg.tx_mode_is_select {
            write_selected_tx_size(enc, &mut kf.tx_size[cat][ctx], bsize, depth, max_depths);
        }
        // update_stats' search-ctx adaptation (partition_search.c:510-527):
        // gated on the SEARCH-time tx mode, not on whether the writer coded
        // the symbol (KB-41 root #12, `PackCfg::search_tx_mode_is_select`).
        if cfg.search_tx_mode_is_select && cfg.allow_update_cdf {
            aom_dsp::entropy::cdf::update_cdf(
                &mut tile.search_tx_size[cat][ctx],
                depth as i32,
                max_depths + 1,
            );
        }
    }

    // ---- 3. coefficient payload: REPLAY the retained OUTPUT_ENABLED leaf
    //     encode when the winner walk kept it; RE-ENCODE only for leaf
    //     classes that carry no replay contract. ----
    // C's `write_modes_b` reads `cb_coef_buff` — the coefficients the
    // OUTPUT_ENABLED encode wrote — it does not re-encode. `winner.replay`
    // is that buffer: the pick's output-enabled walk ran this identical
    // leaf encode on the same ctx state, and its txbs carry the final
    // qcoeff/eob/tx_type the writer below consumes. The pack pass still
    // owes the persistent above/left ctx stamps, so `stamp_leaf_ctx`
    // re-runs the encode's steps 4+6 on THIS pass's TileCtxState (the
    // cached txb_skip_ctx/dc_sign_ctx pairs come out recomputed-identical).
    // Inter and intrabc winners always carry `None` — their early-return
    // arms stamp a different ctx pattern — and fall through to the
    // re-encode, as does any winner whose walk did not retain.
    // OUTPUT_ENABLED (C bitstream write == the same walk as the SB-root
    // winner encode): the winner tx_type_map must arrive here exactly as the
    // SEARCH left it — both this walk and the search's SB-root walk model
    // C's single OUTPUT_ENABLED pass, whose eob-0 resets go to the frame map,
    // never back into ctx (see encode_b_intra_dry's doc).
    // The retained form stays on the winner (it is read again by the
    // phase-2 pack pass); only a fallback-produced payload is stored below.
    let replayed = winner.replay.is_some();
    let out = match winner.replay.as_deref() {
        Some(compact) => {
            let mut retained = compact.inflate();
            // A retained payload that does not name THIS leaf means the tree
            // was rebuilt after the encode walk — silently emitting it would
            // write another block's coefficients at this position.
            assert!(
                retained.mi_row == mi_row
                    && retained.mi_col == mi_col
                    && retained.bsize == bsize
                    && !winner.is_inter
                    && !winner.use_intrabc,
                "pack replay: retained payload (mi=({},{}) bsize={} inter={} \
                 intrabc={}) does not match the packed leaf at \
                 mi=({mi_row},{mi_col}) bsize={bsize}",
                retained.mi_row,
                retained.mi_col,
                retained.bsize,
                winner.is_inter,
                winner.use_intrabc
            );
            crate::encode_sb::stamp_leaf_ctx(env, tile, winner, &mut retained, true);
            retained
        }
        None => match ibc_pre_out {
            // The intrabc re-encode already ran ahead of the mode-info write
            // (see `ibc_pre_out` above) — its txbs and the skip re-derivation
            // are final.
            Some(o) => o,
            None => encode_b_intra_dry(
                env, tile, recon_y, recon_u, recon_v, cfl, winner, mi_row, mi_col, partition, true,
                true,
            ),
        },
    };

    // ---- 4. write_tokens_b: coefficient bytes, gated on !skip_txfm (always
    //     true in the KEY intra envelope, asserted by encode_b_intra_dry). ----
    if !winner.skip_txfm && cfg.allow_update_cdf && out.u.is_some() {
        update_search_chroma_coeffs(tile, kf, env, &out);
    }
    if !winner.skip_txfm && winner.use_intrabc {
        pack_inter_coefficients(enc, kf, cfg, env, winner, &out, None);
    }

    // The INTRA coefficient write (av1_write_intra_coeffs_mb). Excludes the
    // intrabc COEFF arm handled above; step 5 below runs for BOTH.
    if !winner.skip_txfm && !winner.use_intrabc {
        let uv_tx = av1_get_tx_size_uv(bsize, env.lossless, env.ss_x, env.ss_y);
        if let Some(counts) = inter_cdfs.and_then(|cdf| cdf.tx_type_counts.as_deref_mut()) {
            for txb in out.y.txbs.iter() {
                record_tx_type(counts, txb, winner.tx_size);
            }
            for chroma in [&out.u, &out.v].into_iter().flatten() {
                for txb in chroma.txbs.iter() {
                    record_tx_type(counts, txb, uv_tx);
                }
            }
        }
        // av1_write_intra_coeffs_mb (encodetxb.c:431-472): the 64x64-chunk
        // outer walk, planes INTERLEAVED per chunk (L, then U, then V) — the
        // decoder's read order for coding blocks > 64x64 (KB-1 encoder
        // cross-check). The recon walk produced each plane's txbs in this same
        // chunk-major order, so per-plane cursors consume them in lockstep.
        // Luma mu = mi_size_wide[BLOCK_64X64] = 16; degenerates to
        // plane-sequential (a single chunk) for bsize <= 64x64 — byte-identical
        // to the former three plane loops.
        let max_bw = mi_w.min((env.mi_cols - mi_col).max(0) as usize);
        let max_bh = mi_h.min((env.mi_rows - mi_row).max(0) as usize);
        let mu_w = MI_SIZE_WIDE_B[12].min(max_bw); // BLOCK_64X64
        let mu_h = MI_SIZE_HIGH_B[12].min(max_bh);
        let (ytxw_u, ytxh_u) = (TXS_W[winner.tx_size] >> 2, TXS_H[winner.tx_size] >> 2);
        let (utxw_u, utxh_u) = (TXS_W[uv_tx] >> 2, TXS_H[uv_tx] >> 2);
        let (mut yc, mut uc, mut vc) = (0usize, 0usize, 0usize);
        let mut row = 0usize;
        while row < max_bh {
            let mut col = 0usize;
            while col < max_bw {
                // plane 0 (Y): raster over this chunk's luma tx blocks.
                let uh = (row + mu_h).min(max_bh);
                let uw = (col + mu_w).min(max_bw);
                let mut br = row;
                while br < uh {
                    let mut bc = col;
                    while bc < uw {
                        write_one_txb(
                            enc,
                            kf,
                            cfg,
                            env,
                            winner,
                            &out.y.txbs[yc],
                            winner.tx_size,
                            0,
                        );
                        yc += 1;
                        bc += ytxw_u;
                    }
                    br += ytxh_u;
                }
                // planes 1/2 (U, then V): ss-scaled chunk bounds (C breaks the
                // plane loop when !is_chroma_ref — mono / sub-8x8 luma-only).
                if is_chroma_ref {
                    let cuh = round_pow2((row + mu_h).min(max_bh), env.ss_y);
                    let cuw = round_pow2((col + mu_w).min(max_bw), env.ss_x);
                    if let Some(u) = &out.u {
                        let mut br = row >> env.ss_y;
                        while br < cuh {
                            let mut bc = col >> env.ss_x;
                            while bc < cuw {
                                write_one_txb(enc, kf, cfg, env, winner, &u.txbs[uc], uv_tx, 1);
                                uc += 1;
                                bc += utxw_u;
                            }
                            br += utxh_u;
                        }
                    }
                    if let Some(v) = &out.v {
                        let mut br = row >> env.ss_y;
                        while br < cuh {
                            let mut bc = col >> env.ss_x;
                            while bc < cuw {
                                write_one_txb(enc, kf, cfg, env, winner, &v.txbs[vc], uv_tx, 2);
                                vc += 1;
                                bc += utxw_u;
                            }
                            br += utxh_u;
                        }
                    }
                }
                col += mu_w;
            }
            row += mu_h;
        }
        debug_assert_eq!(yc, out.y.txbs.len(), "mu-64 pack consumed all Y txbs");
        debug_assert!(
            out.u.as_ref().is_none_or(|u| uc == u.txbs.len()),
            "mu-64 pack consumed all U txbs"
        );
        debug_assert!(
            out.v.as_ref().is_none_or(|v| vc == v.txbs.len()),
            "mu-64 pack consumed all V txbs"
        );
    }

    // Hand the payload back for the NEXT pack pass over this tree: the
    // phase-2 `pack_tile_from_trees_lr` re-walks the same winners, and a
    // re-encoded ordinary-intra leaf (replay was `None` this pass) becomes
    // replayable there. The coeff writes above only read `out`; the ctx
    // fields `stamp_leaf_ctx` rewrote are recomputed-identical per pass.
    if !replayed && !winner.is_inter && !winner.use_intrabc {
        winner.replay = Some(crate::encode_sb::RetainedLeaf::compact(&out));
    }

    // ---- 5. neighbour-grid stamp for the next block's Y-mode/skip ctx. ----
    let nbr_kf = MiNbrKf {
        y_mode: winner.mode as i32,
        skip_txfm: i32::from(winner.skip_txfm),
    };
    let nbr_pal =
        (winner.palette_y.is_some() || winner.palette_uv.is_some()).then_some(PaletteNbrKf {
            size: palette_size,
            colors: palette_colors,
        });
    nbr.stamp(
        mi_row,
        mi_col,
        mi_w,
        mi_h,
        env.mi_cols,
        env.mi_rows,
        nbr_kf,
        nbr_pal,
    );
}

/// Pack-stage single-txb coefficient write: emit one txb's bytes via
/// `write_coeffs_txb_full`, reusing the `txb_skip_ctx`/`dc_sign_ctx` the
/// residual recompute already derived (the SAME pair the trellis used to
/// select its rate tables). Called from [`pack_leaf`]'s mu-64 interleaved walk
/// (`av1_write_intra_coeffs_mb`, encodetxb.c:431-472).
#[allow(clippy::too_many_arguments)]
fn write_one_txb(
    enc: &mut OdEcEnc,
    kf: &mut KfFrameContext,
    cfg: &PackCfg,
    env: &SbEncodeEnv,
    winner: &LeafWinner,
    txb: &TxbEncode,
    tx_size: usize,
    plane: usize,
) {
    let plane_type = usize::from(plane > 0);
    let mut dummy = [0u16; 8];
    let ext_tx_cdf: &mut [u16] = if plane_type == 0 {
        let d = ext_tx_derive(
            tx_size,
            false, // is_inter
            env.reduced_tx_set_used,
            txb.tx_type,
            winner.use_filter_intra,
            winner.filter_intra_mode,
            winner.mode,
        );
        match d.eset {
            1 => &mut kf.ext_tx_1ddct[d.square as usize][d.intra_dir as usize],
            2 => &mut kf.ext_tx_dtt4[d.square as usize][d.intra_dir as usize],
            _ => &mut dummy[..],
        }
    } else {
        &mut dummy[..]
    };
    write_coeffs_txb_full(
        enc,
        &mut kf.coeff,
        ext_tx_cdf,
        txb.qcoeff(),
        txb.eob as usize,
        tx_size,
        txb.tx_type,
        plane_type,
        txb.txb_skip_ctx,
        txb.dc_sign_ctx,
        cfg.allow_update_cdf,
        false, // is_inter
        env.reduced_tx_set_used,
        winner.use_filter_intra,
        winner.filter_intra_mode,
        winner.mode,
        cfg.signal_gate,
    );
}

/// Pack (`OUTPUT_ENABLED`) walk over a picked [`SbTree`]: write the
/// partition symbol at each node (`write_modes_sb`'s exact recursion,
/// `bitstream.c`, extended to the `HORZ`/`VERT` rect shapes this port's
/// search also produces — the upstream `write_modes_b`/`write_modes_sb` in
/// `aom-entropy` only handle `NONE`/`SPLIT`), then dispatch [`pack_leaf`] at
/// each `PARTITION_NONE`/rect sub-block. Mirrors
/// [`crate::encode_sb::encode_sb_dry`] shape-for-shape (frame-bound gating
/// for `HORZ`'s/`VERT`'s second sub-block included).
#[allow(clippy::too_many_arguments)]
pub fn pack_sb(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    cfg: &PackCfg,
    kf: &mut KfFrameContext,
    kfs: &mut KfBlockState,
    tile: &mut TileCtxState,
    nbr: &mut MiNbrGrid,
    grid: &crate::partition_pick::ModeGrid,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    cfl: &mut CflCtx,
    tree: &mut SbTree,
    mi_row: i32,
    mi_col: i32,
    bsize: usize,
    sb_current_qindex: i32,
    mut inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
) {
    if mi_row >= env.mi_rows || mi_col >= env.mi_cols {
        return;
    }
    let hbs = (MI_SIZE_WIDE_B[bsize] / 2) as i32;
    let mi_step = hbs;
    let has_rows = mi_row + mi_step < env.mi_rows;
    let has_cols = mi_col + mi_step < env.mi_cols;

    let (p, subsize) = match tree {
        SbTree::Leaf(_) => (PARTITION_NONE, bsize),
        SbTree::Split(_) => (PARTITION_SPLIT, split_subsize(bsize)),
        SbTree::Horz(_) => (
            PARTITION_HORZ,
            get_partition_subsize(bsize, PARTITION_HORZ) as usize,
        ),
        SbTree::Vert(_) => (
            PARTITION_VERT,
            get_partition_subsize(bsize, PARTITION_VERT) as usize,
        ),
        SbTree::Horz4(_) => (
            PARTITION_HORZ_4,
            get_partition_subsize(bsize, PARTITION_HORZ_4) as usize,
        ),
        SbTree::Vert4(_) => (
            PARTITION_VERT_4,
            get_partition_subsize(bsize, PARTITION_VERT_4) as usize,
        ),
        SbTree::HorzA(_) => (
            PARTITION_HORZ_A,
            get_partition_subsize(bsize, PARTITION_HORZ_A) as usize,
        ),
        SbTree::HorzB(_) => (
            PARTITION_HORZ_B,
            get_partition_subsize(bsize, PARTITION_HORZ_B) as usize,
        ),
        SbTree::VertA(_) => (
            PARTITION_VERT_A,
            get_partition_subsize(bsize, PARTITION_VERT_A) as usize,
        ),
        SbTree::VertB(_) => (
            PARTITION_VERT_B,
            get_partition_subsize(bsize, PARTITION_VERT_B) as usize,
        ),
        // Off-frame placeholder: unreachable here (the entry guard returned
        // for its off-frame origin), but the match must be exhaustive.
        SbTree::Absent => return,
    };

    if bsize >= 3 {
        // BLOCK_8X8: write_partition's own internal size gate makes this
        // redundant for smaller sizes, but partition_plane_context's
        // neighbour read is only meaningful (and only computed by the
        // search) from 8x8 up -- matches rd_pick_partition_real's own
        // `bsize_at_least_8x8` gate.
        let ctx = partition_plane_context(
            &tile.above_pctx,
            &tile.left_pctx,
            mi_row as usize,
            mi_col as usize,
            bsize,
        ) as usize;
        write_partition(
            enc,
            &mut kf.partition[ctx],
            partition_cdf_length(bsize),
            p,
            has_rows,
            has_cols,
            bsize,
        );
    }

    match tree {
        SbTree::Leaf(w) => {
            pack_leaf(
                enc,
                env,
                cfg,
                kf,
                kfs,
                tile,
                nbr,
                grid,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                w,
                mi_row,
                mi_col,
                PARTITION_NONE as usize,
                sb_current_qindex,
                inter_cdfs.as_deref_mut(),
            );
        }
        SbTree::Split(children) => {
            for (idx, child) in children.iter_mut().enumerate() {
                let y = mi_row + ((idx as i32) >> 1) * hbs;
                let x = mi_col + ((idx as i32) & 1) * hbs;
                pack_sb(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    child,
                    y,
                    x,
                    subsize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::Horz(subs) => {
            let [s0, s1] = &mut **subs;
            pack_leaf(
                enc,
                env,
                cfg,
                kf,
                kfs,
                tile,
                nbr,
                grid,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_HORZ as usize,
                sb_current_qindex,
                inter_cdfs.as_deref_mut(),
            );
            if mi_row + hbs < env.mi_rows {
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s1,
                    mi_row + hbs,
                    mi_col,
                    PARTITION_HORZ as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::Vert(subs) => {
            let [s0, s1] = &mut **subs;
            pack_leaf(
                enc,
                env,
                cfg,
                kf,
                kfs,
                tile,
                nbr,
                grid,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_VERT as usize,
                sb_current_qindex,
                inter_cdfs.as_deref_mut(),
            );
            if mi_col + hbs < env.mi_cols {
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s1,
                    mi_row,
                    mi_col + hbs,
                    PARTITION_VERT as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::Horz4(subs) => {
            // encode_sb PARTITION_HORZ_4 (:1690-1697): 4 strips at
            // mi_row + i*quarter_step, i>0 gated by the frame bound.
            let quarter_step = (MI_SIZE_WIDE_B[bsize] / 4) as i32;
            for (i, s) in subs.iter_mut().enumerate() {
                let this_mi_row = mi_row + (i as i32) * quarter_step;
                if i > 0 && this_mi_row >= env.mi_rows {
                    break;
                }
                // A strip past the frame edge is absent (`rd_pick_4partition` broke
                // out before it, C partition_search.c:3948); every in-frame strip won.
                let s = s.as_mut().expect("in-frame 4-way strip carries a winner");
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    this_mi_row,
                    mi_col,
                    PARTITION_HORZ_4 as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::Vert4(subs) => {
            // encode_sb PARTITION_VERT_4 (:1699-1705): 4 strips at
            // mi_col + i*quarter_step, i>0 gated by the frame bound.
            let quarter_step = (MI_SIZE_WIDE_B[bsize] / 4) as i32;
            for (i, s) in subs.iter_mut().enumerate() {
                let this_mi_col = mi_col + (i as i32) * quarter_step;
                if i > 0 && this_mi_col >= env.mi_cols {
                    break;
                }
                // A strip past the frame edge is absent (`rd_pick_4partition` broke
                // out before it, C partition_search.c:3948); every in-frame strip won.
                let s = s.as_mut().expect("in-frame 4-way strip carries a winner");
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    mi_row,
                    this_mi_col,
                    PARTITION_VERT_4 as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::HorzA(subs) => {
            // encode_sb PARTITION_HORZ_A (:1652-1660): interior-only, no
            // frame-bound gating on any of the 3 sub-blocks (module docs on
            // encode_sb.rs's SbTree::HorzA).
            let [s0, s1, s2] = &mut **subs;
            for (s, r, c) in [
                (s0, mi_row, mi_col),
                (s1, mi_row, mi_col + hbs),
                (s2, mi_row + hbs, mi_col),
            ] {
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    r,
                    c,
                    PARTITION_HORZ_A as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::HorzB(subs) => {
            // encode_sb PARTITION_HORZ_B (:1661-1667).
            let [s0, s1, s2] = &mut **subs;
            for (s, r, c) in [
                (s0, mi_row, mi_col),
                (s1, mi_row + hbs, mi_col),
                (s2, mi_row + hbs, mi_col + hbs),
            ] {
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    r,
                    c,
                    PARTITION_HORZ_B as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::VertA(subs) => {
            // encode_sb PARTITION_VERT_A (:1668-1676): column-axis mirror of
            // HORZ_A.
            let [s0, s1, s2] = &mut **subs;
            for (s, r, c) in [
                (s0, mi_row, mi_col),
                (s1, mi_row + hbs, mi_col),
                (s2, mi_row, mi_col + hbs),
            ] {
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    r,
                    c,
                    PARTITION_VERT_A as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        SbTree::VertB(subs) => {
            // encode_sb PARTITION_VERT_B (:1677-1684): column-axis mirror of
            // HORZ_B.
            let [s0, s1, s2] = &mut **subs;
            for (s, r, c) in [
                (s0, mi_row, mi_col),
                (s1, mi_row, mi_col + hbs),
                (s2, mi_row + hbs, mi_col + hbs),
            ] {
                pack_leaf(
                    enc,
                    env,
                    cfg,
                    kf,
                    kfs,
                    tile,
                    nbr,
                    grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    r,
                    c,
                    PARTITION_VERT_B as usize,
                    sb_current_qindex,
                    inter_cdfs.as_deref_mut(),
                );
            }
        }
        // Off-frame placeholder — unreachable past the entry frame-bound guard.
        SbTree::Absent => {}
    }

    update_ext_partition_context(
        &mut tile.above_pctx,
        &mut tile.left_pctx,
        mi_row,
        mi_col,
        subsize,
        bsize,
        p,
    );
}

fn delta_q_sb_rdmult(env: &SbEncodeEnv, pick_cfg: &PickFrameCfg, qindex: i32) -> i32 {
    let Some(dq) = env.deltaq.filter(|dq| !dq.nonrd) else {
        return env.rdmult;
    };
    if let Some(rd) = dq.objective.and_then(|model| model.inter_rdmult) {
        return rd.at_qindex(qindex, env.bd);
    }
    crate::rd::av1_compute_rd_mult_based_on_qindex(
        env.bd,
        crate::rd::FrameUpdateType::Kf,
        qindex,
        if env.tune.iq_tuning {
            crate::rd::TuneMetric::Iq
        } else {
            crate::rd::TuneMetric::Psnr
        },
        if pick_cfg.allintra {
            crate::rd::EncMode::Allintra
        } else {
            crate::rd::EncMode::Good
        },
    )
}

/// Pack a whole tile: search ([`rd_pick_partition_real`]) then pack
/// ([`pack_sb`]) each SB in raster order, threading two independently-
/// progressing [`TileCtxState`]s (search's own save/restore keeps it
/// winners-only by the time it returns, so pack's separate forward-only walk
/// stays in lockstep — see the module docs) and the running
/// [`MiNbrGrid`]/[`KfFrameContext`] — libaom's `write_modes`/`encode_sb_row`
/// tile loop: above context zeroed once per tile, left zeroed at each SB row
/// start. `(mi_row0, mi_col0)` is the tile's first SB position (frame-
/// absolute mi units; `0, 0` for a frame-first single tile). Returns the
/// winning trees (one per SB, row-major) for differential visibility; the
/// entropy-coded bytes accumulate in `enc`.
#[allow(clippy::too_many_arguments)]
pub fn pack_tile(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
) -> Vec<SbTree> {
    pack_tile_lr(
        enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, mi_row0, mi_col0, n_sb_rows,
        n_sb_cols, sb_mi, sb_size, None, None,
    )
}

/// [`pack_tile`] with a cooperative [`enough::Stop`] token, polled once per
/// superblock — delegates to [`pack_tile_pulse`] via [`how_far::StopOnly`].
/// See [`pack_tile_lr_stop`] for the cadence and what a cancellation leaves
/// behind.
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_stop(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    stop: Option<&dyn enough::Stop>,
) -> Result<Vec<SbTree>, enough::StopReason> {
    crate::with_stop_pulse(stop, |pulse| {
        pack_tile_pulse(
            enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, mi_row0, mi_col0,
            n_sb_rows, n_sb_cols, sb_mi, sb_size, pulse,
        )
    })
}

/// [`pack_tile`] with a cooperative [`how_far::Pulse`], polled once per
/// superblock. See [`pack_tile_lr_pulse`] for the cadence and what a
/// cancellation leaves behind.
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_pulse(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    pulse: Option<&dyn how_far::Pulse>,
) -> Result<Vec<SbTree>, enough::StopReason> {
    pack_tile_lr_pulse(
        enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, mi_row0, mi_col0, n_sb_rows,
        n_sb_cols, sb_mi, sb_size, None, None, pulse, None,
    )
}

/// The loop-restoration pack inputs: the frame-level decision
/// (`av1_pick_filter_restoration`'s outcome) whose per-RU parameters are
/// written INTERLEAVED in the tile data at each superblock root, BEFORE the
/// SB's first partition symbol (`loop_restoration_write_sb_coeffs`,
/// av1/encoder/bitstream.c — the exact mirror of the decoder's
/// `loop_restoration_read_sb_coeffs` placement already proven byte-exact on
/// the decode side).
pub struct LrPackParams<'a> {
    /// Frame geometry + per-plane `frame_restoration_type` / unit sizes.
    pub cfg: LrFrameConfig,
    /// Per-plane unit params in unit-grid raster order (empty for
    /// `RESTORE_NONE` planes).
    pub units: [&'a [LrUnitInfo]; 3],
    pub num_planes: usize,
}

/// [`pack_tile`] plus the interleaved loop-restoration unit writes.
/// `lr = None` is byte-identical to [`pack_tile`].
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_lr(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    lr: Option<&LrPackParams<'_>>,
    inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
) -> Vec<SbTree> {
    // A `None` token is never polled, so this cannot stop; discarding the
    // `Ok` keeps the historical signature infallible.
    pack_tile_lr_pulse(
        enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, mi_row0, mi_col0, n_sb_rows,
        n_sb_cols, sb_mi, sb_size, lr, inter_cdfs, None, None,
    )
    .unwrap_or_else(|_| unreachable!("a None stop token cannot cancel"))
}

/// [`pack_tile_lr`] with a cooperative [`enough::Stop`] token, polled once per
/// SUPERBLOCK of the tile — delegates to [`pack_tile_lr_pulse`] via
/// [`how_far::StopOnly`].
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_lr_stop(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv<'_>,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    lr: Option<&LrPackParams<'_>>,
    inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
    stop: Option<&dyn enough::Stop>,
    motion: Option<([i8; 8], &mut Vec<aom_dsp::entropy::motion_field::MvRefCell>)>,
) -> Result<Vec<SbTree>, enough::StopReason> {
    crate::with_stop_pulse(stop, |pulse| {
        pack_tile_lr_pulse(
            enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, mi_row0, mi_col0,
            n_sb_rows, n_sb_cols, sb_mi, sb_size, lr, inter_cdfs, pulse, motion,
        )
    })
}

/// [`pack_tile_lr`] with a cooperative [`how_far::Pulse`], polled once per
/// SUPERBLOCK of the tile.
///
/// The encoder had no cancellation at all, which is not a theoretical gap: with
/// screen-content tools on, the IntraBC DV search runs **~80 s on a single
/// 1080p screenshot at `--cpu-used 6`** (CLAUDE.md KB-41's perf note) against
/// ~1 s for the oracle, and a `--cpu-used 4` cell had not finished after 40
/// minutes. A caller that changes its mind — or a server shedding load — had no
/// way to say so.
///
/// A poll BETWEEN superblocks cannot alter a coded bit (the check only reads
/// the token), so the cadence is per-SB rather than per-row — a single
/// pathological SB row cannot run unbounded between polls. Returns
/// `Err(StopReason)` with the entropy coder and recon planes PARTIALLY written
/// — for a cancelled encode, whose caller discards them.
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_lr_pulse<'a>(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv<'a>,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    lr: Option<&LrPackParams<'_>>,
    inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
    stop: Option<&'a dyn how_far::Pulse>,
    motion: Option<([i8; 8], &mut Vec<aom_dsp::entropy::motion_field::MvRefCell>)>,
) -> Result<Vec<SbTree>, enough::StopReason> {
    crate::with_latched_pulse(stop, |latched| {
        pack_tile_lr_pulse_inner(
            enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, mi_row0, mi_col0,
            n_sb_rows, n_sb_cols, sb_mi, sb_size, lr, inter_cdfs, latched, motion,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_tile_lr_pulse_inner<'a>(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv<'a>,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    lr: Option<&LrPackParams<'_>>,
    mut inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
    stop: Option<&'a dyn how_far::Pulse>,
    motion: Option<([i8; 8], &mut Vec<aom_dsp::entropy::motion_field::MvRefCell>)>,
) -> Result<Vec<SbTree>, enough::StopReason> {
    // C write_modes (bitstream.c): `w->allow_update_cdf = !large_scale_tile
    // && !disable_cdf_update` — the tile writer's symbol adaptation gate
    // (aom_write_symbol adapts iff set). large_scale_tile is out of this
    // envelope (0).
    enc.allow_update_cdf = pack_cfg.allow_update_cdf;

    let mi_cols = env.mi_cols as usize;
    let mut search_tile = TileCtxState::zeroed(mi_cols);
    search_tile.seed_search_palette(kf);
    search_tile.motion_error_per_bit.set(
        pick_cfg
            .inter
            .map(|_| crate::rd::av1_set_error_per_bit(env.rdmult)),
    );
    let mut pack_tile_ctx = TileCtxState::zeroed(mi_cols);
    pack_tile_ctx.seed_search_palette(kf);
    let mut grid = ModeGrid::dc_screen(
        env.mi_rows as usize,
        mi_cols,
        pick_cfg.palette_costs.is_some(),
        pick_cfg.intrabc.is_some() || pick_cfg.inter.is_some(),
    );
    let mut nbr = MiNbrGrid::zeroed(mi_cols);
    if let Some((side, _)) = &motion {
        let n = mi_cols.div_ceil(2) * (env.mi_rows as usize).div_ceil(2);
        nbr.frame_motion = Some((*side, vec![Default::default(); n]));
    }
    let mut kfs = kf_block_state(pack_cfg, env, sb_mi);
    let mut trees = Vec::new();
    // `av1_reset_loop_restoration` (write_modes, bitstream.c): per-tile LR
    // delta-coding references.
    let mut lr_refs = LrRefState::default();

    // `part_sf.partition_search_type == VAR_BASED_PARTITION` — allintra
    // speed >= 7 exactly (speed_features.c:571 is its only allintra setter;
    // `SpeedFeatures::partition_search_type` documents the field, derived
    // inline here per the established `cfg.allintra && cfg.speed >= N`
    // pattern). Flips the per-SB encoder from the RD partition search to
    // `av1_choose_var_based_partitioning` + `av1_rd_use_partition`
    // (encode_rd_sb, encodeframe.c:876-895).
    let use_var_based_partition = pick_cfg.allintra && pick_cfg.speed >= 7;
    // `part_sf.partition_search_type == FIXED_PARTITION` — the SCM trial
    // encodes (`av1_determine_sc_tools_with_encoding` ->
    // `set_encoding_params_for_screen_content`, encoder_utils.c:1187-1208):
    // `av1_set_fixed_partitioning` pre-stamps a uniform grid and
    // `av1_rd_use_partition` replays it — the same walk the VBP arm uses,
    // minus the variance tree. Only `key_frame`'s zenaom-mode trial passes
    // set `fixed_partition_size`; every production encode reads `None`.
    let use_fixed_partition = pick_cfg.fixed_partition_size.is_some();
    // `PickFrameCfg::fs_sf` must be RESOLVED by the caller, not defaulted
    // (KB-32). Since KB-28 the walk carries the TRUE crop dims
    // (`SbEncodeEnv::frame_{width,height}` = `cm->width`/`cm->height`), so
    // these checks are now EXACT rather than "unambiguous only >= 3 px clear
    // of a boundary" — a caller that silently left `fs_sf` at `Default` on a
    // big frame fails on every frame, not just the ones comfortably clear of
    // the predicate. That is exactly how KB-32's two roots were able to hide.
    {
        env.assert_crop_dims_match_mi("pack_tile");
        let min_px = env.frame_min_dim();
        let want_large = pick_cfg.allintra && pick_cfg.speed >= 8 && min_px >= 720;
        assert_eq!(
            pick_cfg.fs_sf.vbp.force_large_partition_blocks_intra,
            want_large,
            "fs_sf.vbp.force_large_partition_blocks_intra is {} on a {}x{} crop \
             (short side {min_px}) at allintra={} speed={} — resolve it from the \
             frame's real dimensions (speed_features.c:326-328)",
            pick_cfg.fs_sf.vbp.force_large_partition_blocks_intra,
            env.frame_width,
            env.frame_height,
            pick_cfg.allintra,
            pick_cfg.speed
        );
        assert_eq!(
            pick_cfg.fs_sf.is_4k_or_larger,
            min_px >= 2160,
            "fs_sf.is_4k_or_larger is {} on a {}x{} crop (short side {min_px}) \
             — speed_features.c:172",
            pick_cfg.fs_sf.is_4k_or_larger,
            env.frame_width,
            env.frame_height
        );
    }
    let mut vbp_stamps = if use_var_based_partition || use_fixed_partition {
        vec![0u8; env.mi_rows as usize * mi_cols]
    } else {
        Vec::new()
    };
    let vbp_frame = if use_var_based_partition {
        Some(crate::var_part::VbpFrame {
            mi_rows: env.mi_rows,
            mi_cols: env.mi_cols,
            // Single-tile envelope: tile ends == frame ends (the env's
            // tile_row_end/tile_col_end are unclamped sentinels).
            tile_mi_row_end: env.mi_rows.min(env.tile_row_end),
            tile_mi_col_end: env.mi_cols.min(env.tile_col_end),
            // `num_pixels = cm->width * cm->height` (var_based_part.c:667) —
            // the TRUE crop area, NOT the mi-aligned one. KB-28: this used the
            // mi extent and refused to encode wherever the two could straddle
            // `RESOLUTION_720P` (var_based_part.c:547), which an exactly
            // 1280x720 frame does.
            num_pixels: env.frame_num_pixels(),
            sb_size,
            qindex: pick_cfg.qindex,
            bit_depth: env.bd,
            ss_x: if env.monochrome { 1 } else { env.ss_x },
            ss_y: if env.monochrome { 1 } else { env.ss_y },
            // Resolved by the caller from the frame's real dimensions — this
            // walk deliberately does not re-derive it (KB-32 / playbook §13).
            sf: pick_cfg.fs_sf.vbp,
        })
    } else {
        None
    };
    // Variance Boost delta-q: the SEARCH-side running `xd->current_base_qindex`
    // (reset to base at the tile start, encodeframe.c:1235; advanced per SB by
    // `av1_update_state` — unconditionally on this KEY-intra envelope, where
    // the SB-root `skip_txfm` is structurally 0 so the `bsize != sb_size ||
    // !skip` gate always passes). The WRITE side keeps its own identical
    // tracker inside [`KfBlockState`] (`write_delta_q_params`' semantics).
    let mut search_base_qindex = env
        .deltaq
        .map(|d| d.base_qindex)
        .unwrap_or(pack_cfg.base_qindex);

    // `INTERNAL_COST_UPD_SBROW` carries ONE derivation across the whole SB row
    // (C fills `x->coeff_costs`/`x->mode_costs` at `mi_col == tile mi_col_start`
    // and they persist until the next refresh — `skip_cost_update`,
    // encodeframe_utils.c:1556-1564). Row-scoped so the tile's first row starts
    // from a fresh derivation like every other row.
    for r in 0..n_sb_rows {
        let mut row_real: Option<crate::real_costs::RealCosts> = None;
        let mut row_mv_costs = None;
        search_tile.left_ectx = [[0; 32]; 3];
        search_tile.left_pctx = [0; 32];
        search_tile.left_tctx = [aom_dsp::entropy::partition::TXFM_CTX_INIT; 32];
        pack_tile_ctx.left_ectx = [[0; 32]; 3];
        pack_tile_ctx.left_pctx = [0; 32];
        pack_tile_ctx.left_tctx = [aom_dsp::entropy::partition::TXFM_CTX_INIT; 32];
        nbr.zero_left();
        for c in 0..n_sb_cols {
            // Cooperative cancellation, once per SUPERBLOCK — see
            // `pack_tile_lr_stop`'s doc for the cadence rationale. Per-SB (not
            // per-row) so a single pathological row cannot run unbounded.
            if let Some(s) = stop {
                s.check()?;
            }
            let mi_row = mi_row0 + r * sb_mi;
            let mi_col = mi_col0 + c * sb_mi;

            // `setup_delta_q` (encodeframe.c:341, DELTA_Q_VARIANCE_BOOST):
            // derive this SB's qindex from source variance against the
            // running base, re-select the quantizer rows
            // (`av1_init_plane_quantizers` -> `set_q_index`) and recompute
            // the SB base rdmult from the ADJUSTED qindex (the allintra
            // variance modifier below folds on top, exactly C's
            // init_plane_quantizers -> setup_block_rdmult order).
            let (sb_current_qindex, dq_rows) = if let Some(dq) = &env.deltaq {
                // `setup_delta_q` (encodeframe.c:330-355): the mode dispatch
                // (wiener map / wavelet energy / source variance) then
                // deadzone-quantize against the running base via
                // `av1_adjust_q_from_delta_q_res` — shared helper so every
                // emit pass derives the same per-SB sequence.
                let sb_off = env.y_off(mi_row, mi_col);
                let adjusted = dq.sb_qindex(
                    env.src_y,
                    sb_off,
                    env.stride,
                    env.bd,
                    mi_row,
                    mi_col,
                    search_base_qindex,
                );
                // av1_update_state: advance the running base (see the init
                // comment for the always-true gate on this envelope).
                search_base_qindex = adjusted;
                let rows = (
                    aom_dsp::quant::set_q_index(dq.quants, dq.deq, adjusted as usize, 0),
                    aom_dsp::quant::set_q_index(dq.quants, dq.deq, adjusted as usize, 1),
                    aom_dsp::quant::set_q_index(dq.quants, dq.deq, adjusted as usize, 2),
                );
                (adjusted, Some(rows))
            } else {
                (pack_cfg.base_qindex, None)
            };
            let sb_base_rdmult = delta_q_sb_rdmult(env, pick_cfg, sb_current_qindex);
            if dq_rows.is_some() && pick_cfg.inter.is_some() {
                // Reinitializing the quantizer also resets errorperbit.
                search_tile
                    .motion_error_per_bit
                    .set(Some(crate::rd::av1_set_error_per_bit(sb_base_rdmult)));
            }

            // ALLINTRA SB-root rdmult modifier (setup_block_rdmult,
            // partition_search.c:652/5710-5722): computed ONCE per SB from
            // the whole-SB source variance, then held constant for every
            // node/leaf below it (both the search and the pack walk use the
            // SAME folded env for this SB). NOT on the VAR_BASED_PARTITION
            // path: only av1_rd_pick_partition's SB root recomputes
            // `x->intra_sb_rdmult_modifier` (:5715) — `encode_rd_sb`'s VBP
            // arm leaves it at the per-SB reset 128 (encodeframe.c:1303), so
            // setup_block_rdmult's ALLINTRA fold is IDENTITY at speed >= 7.
            // The FIXED_PARTITION (SCM-trial) arm is identical: the replay is
            // `av1_rd_use_partition`, which never touches the modifier.
            let intra_modifier =
                if pick_cfg.allintra && !use_var_based_partition && !use_fixed_partition {
                    let mi_w = MI_SIZE_WIDE_B[sb_size] as i32;
                    let mi_h = MI_SIZE_HIGH_B[sb_size] as i32;
                    let ref_off_y = env.y_off(mi_row, mi_col);
                    let mb_to_right_edge = (env.mi_cols - mi_w - mi_col) * 4 * 8;
                    let mb_to_bottom_edge = (env.mi_rows - mi_h - mi_row) * 4 * 8;
                    let (var_min, var_max) = crate::partition_pick::log_sub_block_var(
                        env.src_y,
                        ref_off_y,
                        env.stride,
                        sb_size,
                        mb_to_right_edge,
                        mb_to_bottom_edge,
                        env.bd,
                    );
                    crate::partition_pick::intra_sb_rdmult_modifier(var_min, var_max)
                } else {
                    128
                };
            // `av1_set_ssim_rdmult` at the SB-ROOT node (setup_block_rdmult's
            // tune arm, partition_search.c:628-631 — the NONRD walks run it
            // too, only `av1_get_cb_rdmult` is nonrd-gated): the geometric
            // mean of the 16x16 scaling factors under the whole SB, folded
            // BEFORE the ALLINTRA modifier — C's :628 -> :652 order. Then
            // every deeper node re-folds via `env.node_env` (KB-59).
            let sb_deltaq = env
                .deltaq
                .map(|dq| dq.with_sb_rdmult(mi_row, mi_col, sb_base_rdmult));
            let sb_rdmult = {
                let pre = match &env.ssim {
                    Some(sc) => crate::allintra_vis::ssim_fold_rdmult(
                        sc.factors,
                        sc.cols,
                        env.mi_cols,
                        env.mi_rows,
                        sb_size,
                        mi_row,
                        mi_col,
                        sb_base_rdmult,
                    ),
                    None => sb_deltaq.map_or(sb_base_rdmult, |dq| {
                        dq.node_rdmult(sb_size, mi_row, mi_col, sb_base_rdmult)
                    }),
                };
                crate::partition_pick::fold_intra_sb_rdmult(pre, intra_modifier)
            };
            // The per-node fold's per-SB inputs: `x->rdmult` at the ssim
            // arm's entry (this SB's delta-q value, or the frame RDMULT) +
            // `x->intra_sb_rdmult_modifier` — both restamped per SB.
            let sb_ssim = env.ssim.map(|sc| crate::encode_sb::SsimRdmult {
                pre_rdmult: sb_base_rdmult,
                intra_modifier,
                ..sc
            });
            // Coefficient AND mode cost update, `INTERNAL_COST_UPD_SB` (speed 0's
            // default; `av1_set_cost_upd_freq` -> `av1_fill_coeff_costs(&x->coeff_costs,
            // xd->tile_ctx, ...)` AND `av1_fill_mode_rates(cm, &x->mode_costs,
            // xd->tile_ctx)`, encodeframe_utils.c:1643/1658). Real libaom re-derives BOTH
            // the LV_MAP_COEFF_COST / eob tables AND every `av1_fill_mode_rates` table
            // (y_mode / tx_size / angle_delta / partition / skip / cfl / intra tx-type)
            // from the CURRENT (adapting) tile entropy context at the start of every
            // superblock; the search + encode of this SB then use those costs, so as the
            // CDFs adapt over the frame the RD rate tracks them. `kf` adapted through
            // every prior SB's `pack_sb` (the search doesn't touch it), so a full
            // `derive_real_costs(kf, .., None)` here reproduces both updates in one shot. Static
            // frame-init costs diverge on steep content, which codes enough symbols to
            // move the CDFs and flip near-tie mode decisions (e.g. DC vs a directional
            // mode on a steep diagonal ramp); SB 0 / single-SB frames read the frame-init
            // defaults unchanged, since nothing adapted yet.
            // KB-12: allintra speed >= 9 flips coeff/mode_cost_upd_level to
            // INTERNAL_COST_UPD_SBROW framesize-INdependently
            // (speed_features.c:593-594), and the framesize-DEPENDENT pass
            // then demotes it to INTERNAL_COST_UPD_OFF -- but ONLY below 4k
            // (:648-651, `if (!is_4k_or_larger)`). KB-32 root #2: the port
            // hardcoded OFF at speed 9, dropping the per-SB-ROW refresh on
            // every 4k+ frame. INTERNAL_COST_UPD_SB (speeds 0-8) refreshes at
            // every SB; SBROW refreshes at the tile's first column only
            // (`skip_cost_update`'s `mi_col != tile_info->mi_col_start` early
            // return, encodeframe_utils.c:1564) and the row carries it.
            let refresh = if !(pick_cfg.allintra && pick_cfg.speed >= 9) {
                true // INTERNAL_COST_UPD_SB
            } else if pick_cfg.fs_sf.is_4k_or_larger {
                c == 0 // INTERNAL_COST_UPD_SBROW
            } else {
                false // INTERNAL_COST_UPD_OFF
            };
            if refresh {
                row_real = Some(crate::real_costs::derive_real_costs_for_tile(
                    kf,
                    pick_cfg.enable_filter_intra,
                    Some((
                        &pack_tile_ctx.search_palette_y_mode,
                        &pack_tile_ctx.search_palette_y_size,
                        &pack_tile_ctx.search_tx_size,
                    )),
                    inter_cdfs.as_deref(),
                    pack_tile_ctx.search_chroma_coeff.as_deref(),
                ));
            }
            let sb_real: Option<&crate::real_costs::RealCosts> = row_real.as_ref();
            // INTERNAL_COST_UPD_SB, inter arm: `av1_fill_mode_rates`' inter
            // tables (intra_inter/single_ref/newmv/zeromv/refmv/drl) re-derive
            // from the CURRENT (adapting) inter CDFs at every SB, exactly like
            // the intra tables above. SB 0 reads the frame-init defaults.
            let sb_inter_costs = inter_cdfs
                .as_deref()
                .map(crate::inter_costs::derive_inter_mode_costs);
            let sb_interp_costs = inter_cdfs
                .as_deref()
                .filter(|c| c.write_interp_filter)
                .map(|c| crate::interp_rd::SwitchableInterpCosts::from_cdfs(&c.switchable_interp));
            if let Some(ic) = pick_cfg.inter
                && ic.cpu_used > 0
                && (ic.cpu_used < 3 || c == 0)
                && let Some(cdfs) = inter_cdfs.as_deref()
            {
                row_mv_costs = Some(cdfs.mv_costs(ic.mv_precision()));
            }
            // Variance-Boost delta-q per-SB quantizer rows (None = identity when
            // delta-q is off — env.rows_* — so speeds 0-9 stay byte-unchanged).
            let sb_env = if let Some(sb_real) = &sb_real {
                SbEncodeEnv {
                    rdmult: sb_rdmult,
                    ssim: sb_ssim,
                    deltaq: sb_deltaq,
                    coeff_costs_y: &sb_real.coeff_costs_y,
                    coeff_costs_uv: &sb_real.coeff_costs_uv,
                    tx_type_costs: &sb_real.tx_type_costs_y,
                    txfm_partition_costs: sb_real.txfm_partition_costs,
                    rows_y: dq_rows.as_ref().map(|r| &r.0).unwrap_or(env.rows_y),
                    rows_u: dq_rows.as_ref().map(|r| &r.1).unwrap_or(env.rows_u),
                    rows_v: dq_rows.as_ref().map(|r| &r.2).unwrap_or(env.rows_v),
                    // The fn's own token (not env's): every inner poll reads
                    // `env.stop` — stamping it here is what makes the
                    // partition-node / leaf / candidate checks live.
                    stop,
                    ..*env
                }
            } else {
                SbEncodeEnv {
                    rdmult: sb_rdmult,
                    ssim: sb_ssim,
                    deltaq: sb_deltaq,
                    rows_y: dq_rows.as_ref().map(|r| &r.0).unwrap_or(env.rows_y),
                    rows_u: dq_rows.as_ref().map(|r| &r.1).unwrap_or(env.rows_u),
                    rows_v: dq_rows.as_ref().map(|r| &r.2).unwrap_or(env.rows_v),
                    stop,
                    ..*env
                }
            };
            // KB-12: at speed >= 9 (allintra, <4k) `cost_upd_off` is true and
            // `sb_real` is None -> INTERNAL_COST_UPD_OFF: the SB reads the
            // FRAME-INIT cost tables (`pick_cfg`). Speeds 0-8 keep `sb_real`
            // Some -> the per-SB `derive_real_costs` refresh, byte-identical to
            // the pre-Option behaviour.
            let mut sb_pick_cfg = match &sb_real {
                Some(sb_real) => PickFrameCfg {
                    // `x->qindex` (set by `init_plane_quantizers` to the
                    // delta-q-adjusted SB qindex): every search-time
                    // qindex read — the HORZ4/VERT4 num_win_thresh prune,
                    // the rect-split qidx prune, tx early-skip thresholds —
                    // sees the SB value, == frame base when delta-q is off.
                    qindex: sb_current_qindex,
                    mode_costs: &sb_real.mode_costs,
                    // KB-41: the palette size / colour-index tables follow the
                    // same refresh as every other mode cost (rd.c fills them in
                    // av1_fill_mode_rates); before, the searches read the
                    // FRAME-INIT tables for the whole frame. `None` stays None
                    // (the --enable-palette knob gate).
                    palette_costs: pick_cfg.palette_costs.map(|_| &sb_real.palette_costs),
                    tx_size_costs: &sb_real.tx_size_costs,
                    skip_costs: &sb_real.skip_costs,
                    tx_type_costs_y: &sb_real.tx_type_costs_y,
                    intra_uv_mode_cost: &sb_real.mode_costs.intra_uv_mode_cost,
                    cfl_costs: &sb_real.cfl_costs,
                    partition_costs: &sb_real.partition_costs,
                    // partition_cdfs stays the FRAME-INIT table (the `..*pick_cfg`
                    // spread): C's `set_partition_cost_for_edge_blk`
                    // (partition_search.c:3415) gathers from `cm->fc->partition_cdf`
                    // — the frame-level context, which does NOT adapt during the
                    // frame — NOT from the per-SB-updated tile context that feeds
                    // `partition_costs` above (a shipped-libaom mixed-source quirk,
                    // measured: C's edge gather rows == default_partition_cdf at
                    // every bottom-edge node of the 196x196 encode while its
                    // interior costs track the adapting tile state).
                    inter: match (&sb_inter_costs, pick_cfg.inter) {
                        (Some(c), Some(ic)) => Some(crate::partition_pick::InterSearchCfg {
                            costs: c,
                            interp_costs: sb_interp_costs.as_ref().unwrap_or(ic.interp_costs),
                            mv_costs: row_mv_costs.as_ref(),
                            ..ic
                        }),
                        _ => pick_cfg.inter,
                    },
                    ..*pick_cfg
                },
                None => PickFrameCfg {
                    // Same `x->qindex` override as the Some arm.
                    qindex: sb_current_qindex,
                    inter: match (&sb_inter_costs, pick_cfg.inter) {
                        (Some(c), Some(ic)) => Some(crate::partition_pick::InterSearchCfg {
                            costs: c,
                            interp_costs: sb_interp_costs.as_ref().unwrap_or(ic.interp_costs),
                            mv_costs: row_mv_costs.as_ref(),
                            ..ic
                        }),
                        _ => pick_cfg.inter,
                    },
                    ..*pick_cfg
                },
            };

            // GOOD refreshes displacement-vector costs from the tile CDFs
            // before each superblock (av1_set_cost_upd_freq).
            let dv_costs = sb_pick_cfg
                .intrabc
                .filter(|_| !pick_cfg.allintra && pack_cfg.allow_update_cdf && (r != 0 || c != 0))
                .map(|_| {
                    crate::intrabc_search::fill_dv_costs(
                        &kf.ndvc_joints,
                        &kf.ndvc_comp0,
                        &kf.ndvc_comp1,
                    )
                });
            if let (Some(intrabc), Some(costs)) = (&mut sb_pick_cfg.intrabc, dv_costs.as_ref()) {
                intrabc.dv_costs = costs;
            }
            if let (Some(inter), Some(rows)) = (&mut sb_pick_cfg.inter, &dq_rows) {
                inter.dequant_ac = i32::from(rows.0.dequant[1]);
            }
            // use_auto_max_partition excludes screen content and overlays.
            // Their references still supply the other simple-motion features.
            if !sb_pick_cfg.allow_screen_content_tools
                && let Some(inter) = sb_pick_cfg.inter
                && !matches!(
                    inter.update_type,
                    crate::rd::FrameUpdateType::Overlay | crate::rd::FrameUpdateType::IntnlOverlay
                )
                && let Some(model) = inter.max_partition_model
                && let Some(max_partition) = model.predict(
                    env.src_y_frame,
                    env.stride,
                    mi_row as usize * 4,
                    mi_col as usize * 4,
                    sb_pick_cfg.qindex,
                    env.rdmult,
                    env.bd,
                    inter.mv_costs,
                )
            {
                sb_pick_cfg.max_partition_size = max_partition
                    .min(sb_pick_cfg.max_partition_size)
                    .max(sb_pick_cfg.min_partition_size);
            }
            let mut cfl_search = CflCtx::new(env.ss_x as i32, env.ss_y as i32);
            let mut visits = Vec::new();
            // x->source_variance: 0 at the top of a fresh SB in this
            // single-SB-frame-scoped harness (no prior-SB carry-over
            // modelled — see rd_pick_partition_real's own module docs on
            // this in/out param). By the time any AB stage actually reads
            // it (bsize >= 16x16), an earlier leaf search within THIS SAME
            // node's own NONE/SPLIT/RECT stages has always already
            // overwritten it in every case this port's envelope reaches.
            let mut last_source_variance = 0u32;
            // `x->part_search_info`'s intra-CNN half. C's storage is per
            // MACROBLOCK (i.e. per tile worker) but it is invalidated at every
            // superblock — `x->part_search_info.cnn_output_valid = 0`,
            // encodeframe.c:692 — so a fresh one per SB is exactly C's state.
            // (It is invalidated again at every BLOCK_64X64 inside the search,
            // which is what makes it a per-64x64 cache; see KB-PERF-1.)
            let mut part_search_info = crate::cnn_partition::decision::PartitionSearchInfo::new();
            if let Some(ic) = sb_pick_cfg.inter
                && ic.max_partition_model.is_some()
                && ic.mv_costs.is_some()
                && let Some(index) = ic.motion_models.iter().position(Option::is_some)
            {
                let refs = crate::partition_pick::single_mv_refs(
                    &sb_env,
                    &ic,
                    &grid,
                    (mi_row, mi_col),
                    sb_size,
                    0,
                    index as i32 + crate::inter_costs::LAST_FRAME,
                );
                let root_mv = if refs.ref_mv_count > 0 {
                    refs.stack[0]
                } else {
                    refs.global_mv
                };
                part_search_info.simple_motion = Some(
                    crate::inter_partition::SimpleMotionTree::new(sb_size, root_mv),
                );
            }
            let mut tree = if let Some(fixed_bsize) = pick_cfg.fixed_partition_size {
                // `encode_rd_sb`'s FIXED_PARTITION arm (encodeframe.c:914):
                // `av1_set_fixed_partitioning` stamps the uniform grid (with
                // `set_partial_sb_partition`'s largest-fit clip at frame/tile
                // edges), then `av1_rd_use_partition` replays it —
                // do_recon=1 at the SB root -> the OUTPUT_ENABLED winner walk.
                // SCM-trial encodes only (`PickFrameCfg::fixed_partition_size`).
                crate::var_part::set_fixed_partitioning(
                    &mut vbp_stamps,
                    env.mi_rows,
                    env.mi_cols,
                    env.tile_row_end.min(env.mi_rows),
                    env.tile_col_end.min(env.mi_cols),
                    mi_row,
                    mi_col,
                    fixed_bsize,
                    sb_mi,
                );
                let (tree, _stats) = crate::partition_pick::rd_use_partition_real(
                    &sb_env,
                    &sb_pick_cfg,
                    &mut search_tile,
                    &mut grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    &mut cfl_search,
                    &vbp_stamps,
                    mi_row,
                    mi_col,
                    sb_size,
                    /*do_recon=*/ true,
                    &mut visits,
                    &mut last_source_variance,
                );
                tree
            } else if let Some(vf) = &vbp_frame {
                // encode_rd_sb's VAR_BASED_PARTITION arm (encodeframe.c:
                // 876-895): av1_choose_var_based_partitioning fixes the tree.
                // Speed 7 replays it with the full-RD `av1_rd_use_partition`
                // (do_recon=1 at the SB root -> OUTPUT_ENABLED winner walk);
                // speed >= 8 runs the KB-12 single-pass `av1_nonrd_use_
                // partition` nonrd walk. The 16x16 min/max-sub-var split prune
                // (`vbp_prune_16x16_split_using_min_max_sub_blk_var`,
                // speed_features.c:600) is a speed-9 sf — inert <720p but
                // threaded faithfully.
                crate::var_part::choose_var_based_partitioning_key(
                    &mut vbp_stamps,
                    vf,
                    // `base_qindex + x->delta_qindex` clamped
                    // (var_based_part.c:1683-1687): the delta-q-adjusted SB
                    // qindex, == frame base when delta-q is off.
                    sb_current_qindex.clamp(0, 255),
                    env.src_y,
                    env.base_y,
                    env.stride,
                    mi_row,
                    mi_col,
                    /*vbp_prune_16x16_split_using_min_max_sub_blk_var=*/
                    pick_cfg.speed >= 9,
                );
                if pick_cfg.speed >= 8 {
                    crate::partition_pick::nonrd_use_partition_real(
                        &sb_env,
                        &sb_pick_cfg,
                        &mut search_tile,
                        &mut grid,
                        recon_y,
                        recon_u,
                        recon_v,
                        &mut cfl_search,
                        &vbp_stamps,
                        mi_row,
                        mi_col,
                        sb_size,
                        &mut visits,
                        &mut last_source_variance,
                        // `x->color_palette_thresh = 64` — the per-SUPERBLOCK
                        // reset in `encode_sb_row` (encodeframe.c:1297), taken
                        // fresh here for the same reason C takes it there: the
                        // nonrd estimate arm's palette gate lowers it to 32
                        // per leaf and never restores it, so the scope of the
                        // carry is exactly one superblock.
                        &mut 64i32,
                    )
                } else {
                    let (tree, _stats) = crate::partition_pick::rd_use_partition_real(
                        &sb_env,
                        &sb_pick_cfg,
                        &mut search_tile,
                        &mut grid,
                        recon_y,
                        recon_u,
                        recon_v,
                        &mut cfl_search,
                        &vbp_stamps,
                        mi_row,
                        mi_col,
                        sb_size,
                        /*do_recon=*/ true,
                        &mut visits,
                        &mut last_source_variance,
                    );
                    tree
                }
            } else {
                // The SB root discards the NONE-arm mode capture (C passes no
                // parent mode cache at the root).
                let mut root_none_mode_cache = None;
                let (tree, _stats, found) = rd_pick_partition_real(
                    &sb_env,
                    &sb_pick_cfg,
                    &mut search_tile,
                    &mut grid,
                    recon_y,
                    recon_u,
                    recon_v,
                    &mut cfl_search,
                    mi_row,
                    mi_col,
                    sb_size,
                    PartRdStats::invalid(),
                    0,
                    0, // quad_tree_idx: 0 at the SB (64×64) root
                    &mut part_search_info,
                    &mut root_none_mode_cache,
                    None,
                    None, // rect_part_win_info: NULL at the SB root (encodeframe.c:826)
                    &mut visits,
                    &mut last_source_variance,
                );
                // A token that fired inside the walk unwinds to
                // `(None, invalid, false)` — which would TRIP the `found`
                // assert below and panic instead of cancelling. Re-poll
                // first so a partial tree can never reach `pack_sb`.
                if let Some(s) = stop {
                    s.check()?;
                }
                assert!(
                    found,
                    "partition search must find a valid tree at ({mi_row}, {mi_col})"
                );
                tree.expect("found implies a winning tree")
            };
            // Covers the VBP/fixed/nonrd arms: a token fired inside their
            // walk also unwinds here, before the tree can reach `pack_sb`.
            if let Some(s) = stop {
                s.check()?;
            }

            if let Some(models) = sb_pick_cfg.inter.and_then(|inter| inter.inter_rd_models) {
                let mut models = models
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                for (bsize, model) in models.iter_mut().enumerate() {
                    model.fit(bsize);
                }
            }

            // C `write_modes_sb` (bitstream.c:1625-1645): at the superblock
            // root — BEFORE the partition symbol — write every restoration
            // unit whose corner falls inside this SB, per plane, in
            // (plane, rrow, rcol) order. `lr_corners_in_sb` reproduces
            // `av1_loop_restoration_corners_in_sb` (the C gates bsize ==
            // sb_size internally; this loop runs only at SB roots). The LR
            // CDFs adapt inside the SAME tile context (`kf`) as every other
            // symbol.
            if let Some(lr) = lr {
                for plane in 0..lr.num_planes {
                    if lr.cfg.frame_restoration_type[plane] == LR_RESTORE_NONE {
                        continue;
                    }
                    if let Some((rc0, rc1, rr0, rr1)) = lr_corners_in_sb(
                        &lr.cfg, plane, env.ss_x, env.ss_y, mi_row, mi_col, sb_mi, sb_mi,
                    ) {
                        let (hu, _) = lr.cfg.plane_units(plane, env.ss_x, env.ss_y);
                        for rr in rr0..rr1 {
                            for rc in rc0..rc1 {
                                let runit_idx = (rc + rr * hu) as usize;
                                write_lr_unit(
                                    enc,
                                    &lr.units[plane][runit_idx],
                                    lr.cfg.frame_restoration_type[plane],
                                    plane,
                                    &mut lr_refs,
                                    &mut kf.switchable_restore,
                                    &mut kf.wiener_restore,
                                    &mut kf.sgrproj_restore,
                                    pack_cfg.allow_update_cdf,
                                );
                            }
                        }
                    }
                }
            }

            let mut cfl_pack = CflCtx::new(env.ss_x as i32, env.ss_y as i32);
            pack_sb(
                enc,
                &sb_env,
                pack_cfg,
                kf,
                &mut kfs,
                &mut pack_tile_ctx,
                &mut nbr,
                &grid,
                recon_y,
                recon_u,
                recon_v,
                &mut cfl_pack,
                &mut tree,
                mi_row,
                mi_col,
                sb_size,
                sb_current_qindex,
                inter_cdfs.as_deref_mut(),
            );
            // A skipped, unsplit inter superblock carries no delta-q symbol.
            if env.deltaq.is_some_and(|dq| dq.objective.is_some()) && inter_cdfs.is_some() {
                search_base_qindex = kfs.current_base_qindex;
            }
            trees.push(tree);
            if let Some(s) = stop {
                s.advance(1);
            }
        }
    }
    if let (Some((_, out)), Some((_, cells))) = (motion, nbr.frame_motion) {
        *out = cells;
    }
    Ok(trees)
}

/// Phase-2 pack walk for the TWO-PASS (post-filter-search) frame encode:
/// re-walk ALREADY-PICKED [`SbTree`]s — from a phase-1 [`pack_tile`] whose
/// bits were discarded — writing the real bitstream, optionally with the
/// per-unit CDEF strength literals interleaved.
///
/// This models libaom's actual architecture for filters whose parameters
/// are searched AFTER the frame encode but signalled INSIDE the tile data
/// (CDEF): C's encode pass (`encode_sb(.., OUTPUT_ENABLED, ..)`,
/// encodeframe.c) adapts one tile-context copy (seeded from `cm->fc`) and
/// produces the reconstruction; deblock + `av1_cdef_search` run on that
/// recon; `av1_pack_bitstream` then seeds a SECOND fresh tile context from
/// the same `cm->fc` and re-writes every symbol, now emitting `write_cdef`
/// literals. The port's phase 1 is a `pack_tile` call into a throwaway
/// entropy coder (its `kf` adaptation and recon ARE the encode pass); this
/// function is the pack pass. CDEF strength literals are raw
/// (CDF-free) writes, so this pass's `kf` adapts through the IDENTICAL
/// symbol stream phase 1 saw — the per-SB `derive_real_costs(kf)` states
/// match SB-for-SB, and the leaf re-encode reproduces phase 1's
/// coefficients byte-for-byte (the same both-walks-identical argument the
/// fused [`pack_tile`] already rests on, split across two calls).
///
/// `recon_*` MUST arrive in the same initial state phase 1 started from
/// (NOT phase 1's final or deblocked output): the walk re-encodes every
/// leaf, and intra prediction reads recon neighbours as of the walk
/// position. `kf` MUST be a fresh `default_for_qindex` context.
///
/// `cdef`: `Some` = write `cdef.cdef_bits`-wide strength literals per
/// 64x64 unit (the searched [`crate::pickcdef::CdefSearchResult`] mapped
/// into a [`CdefPackState`]); `None` = CDEF-off (byte-identical to the
/// fused [`pack_tile`] walk over the same trees).
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_from_trees(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    trees: &mut [SbTree],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    cdef: Option<CdefPackState>,
) {
    pack_tile_from_trees_lr_pulse(
        enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, trees, mi_row0, mi_col0,
        n_sb_rows, n_sb_cols, sb_mi, sb_size, cdef, None, None, None,
    )
    .unwrap_or_else(|_| unreachable!("a None stop token cannot cancel"))
}

/// [`pack_tile_from_trees_lr_pulse`] with a cooperative [`enough::Stop`]
/// token — delegates via [`how_far::StopOnly`].
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_from_trees_lr(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    trees: &mut [SbTree],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    cdef: Option<CdefPackState>,
    lr: Option<&LrPackParams<'_>>,
    inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
    stop: Option<&dyn enough::Stop>,
) -> Result<(), enough::StopReason> {
    crate::with_stop_pulse(stop, |pulse| {
        pack_tile_from_trees_lr_pulse(
            enc, env, pick_cfg, pack_cfg, kf, recon_y, recon_u, recon_v, trees, mi_row0, mi_col0,
            n_sb_rows, n_sb_cols, sb_mi, sb_size, cdef, lr, inter_cdfs, pulse,
        )
    })
}

/// [`pack_tile_from_trees`] plus the interleaved loop-restoration unit writes
/// [`pack_tile_lr`] performs — i.e. the phase-2 pack for a frame with **CDEF
/// AND loop restoration both on** (`--enable-cdef=1 --enable-restoration=1`).
///
/// Neither predecessor covered that combination: `pack_tile_from_trees` carried
/// only the CDEF strength literals and `pack_tile_lr` only the per-RU
/// restoration params, so a default-config frame had no pack entry point.
/// `lr = None` is byte-identical to [`pack_tile_from_trees`] (it IS that
/// function's body), and the LR block below is the same one `pack_tile_lr`
/// runs, at the same place in the walk (`write_modes_sb`, bitstream.c:1625-1645
/// — at the superblock root, BEFORE the partition symbol, per plane in
/// (plane, rrow, rcol) order), sharing the same tile context so the LR CDFs
/// adapt in step.
///
/// `LrRefState` is reset per call, matching C's `av1_reset_loop_restoration`
/// (called from `write_modes` once per tile) — so the per-RU delta-coding
/// references are tile-local exactly as in `pack_tile_lr`.
#[allow(clippy::too_many_arguments)]
pub fn pack_tile_from_trees_lr_pulse(
    enc: &mut OdEcEnc,
    env: &SbEncodeEnv,
    pick_cfg: &PickFrameCfg,
    pack_cfg: &PackCfg,
    kf: &mut KfFrameContext,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    trees: &mut [SbTree],
    mi_row0: i32,
    mi_col0: i32,
    n_sb_rows: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
    cdef: Option<CdefPackState>,
    lr: Option<&LrPackParams<'_>>,
    mut inter_cdfs: Option<&mut crate::inter_costs::InterFrameCdfs>,
    stop: Option<&dyn how_far::Pulse>,
) -> Result<(), enough::StopReason> {
    // This pass starts a fresh writer. Match the signaled frame CDF
    // policy just as the analysis pass does before writing tile symbols.
    enc.allow_update_cdf = pack_cfg.allow_update_cdf;
    let mut lr_refs = LrRefState::default();
    // `part_sf.partition_search_type == VAR_BASED_PARTITION` — allintra
    // speed >= 7 (speed_features.c:571; same expression pack_tile derives at
    // :1789). The repack's per-SB ALLINTRA rdmult fold below needs it: on the
    // VBP arm `x->intra_sb_rdmult_modifier` stays at the per-SB reset 128
    // (encodeframe.c:1303), so `setup_block_rdmult`'s fold is identity.
    let use_var_based_partition = pick_cfg.allintra && pick_cfg.speed >= 7;
    assert_eq!(
        trees.len(),
        (n_sb_rows * n_sb_cols) as usize,
        "one picked tree per SB"
    );
    let mi_cols = env.mi_cols as usize;
    let mut pack_tile_ctx = TileCtxState::zeroed(mi_cols);
    pack_tile_ctx.seed_search_palette(kf);
    let mut nbr = MiNbrGrid::zeroed(mi_cols);
    let mut kfs = kf_block_state(pack_cfg, env, sb_mi);
    if let Some(c) = cdef {
        kfs.cdef_bits = c.cdef_bits;
        nbr.cdef = Some(c);
    }

    // Rebuild the mode grid from the picked trees for pack_leaf's
    // tx-size-context inter-neighbour override. The override reads only
    // ABOVE/LEFT neighbours (already-coded positions), for which the
    // fully-stamped grid is read-equivalent to phase 1's progressive one.
    let mut grid = crate::partition_pick::ModeGrid::dc_screen(
        env.mi_rows as usize,
        mi_cols,
        pick_cfg.palette_costs.is_some(),
        pick_cfg.intrabc.is_some() || pick_cfg.inter.is_some(),
    );
    for r in 0..n_sb_rows {
        for c in 0..n_sb_cols {
            crate::partition_pick::stamp_grid_from_tree(
                &mut grid,
                &trees[(r * n_sb_cols + c) as usize],
                mi_row0 + r * sb_mi,
                mi_col0 + c * sb_mi,
                sb_size,
                env.mi_rows,
                env.mi_cols,
            );
        }
    }

    // Variance-Boost delta-q running base (mirrors pack_tile's tracker): reset
    // to base at the tile start, advanced per SB by setup_delta_q_variance_boost
    // below. With delta-q OFF this stays the constant base_qindex and every
    // derivation below reduces to pack_tile's `deltaq: None` arm — byte-identical
    // to the pre-tune CDEF repack path.
    let mut search_base_qindex = env
        .deltaq
        .map(|d| d.base_qindex)
        .unwrap_or(pack_cfg.base_qindex);

    for r in 0..n_sb_rows {
        // Cooperative cancellation, once per superblock row of the repack —
        // same rationale as `pack_tile_lr_stop` (a between-SB poll cannot
        // alter a coded bit).
        if let Some(s) = stop {
            s.check()?;
        }
        // See `pack_tile_lr`'s identical declaration — INTERNAL_COST_UPD_SBROW
        // carries one derivation across the row.
        let mut row_real: Option<crate::real_costs::RealCosts> = None;
        pack_tile_ctx.left_ectx = [[0; 32]; 3];
        pack_tile_ctx.left_pctx = [0; 32];
        pack_tile_ctx.left_tctx = [aom_dsp::entropy::partition::TXFM_CTX_INIT; 32];
        nbr.zero_left();
        for c in 0..n_sb_cols {
            let mi_row = mi_row0 + r * sb_mi;
            let mi_col = mi_col0 + c * sb_mi;

            // Per-SB delta-q derivation — mirrors pack_tile's (same source-only
            // inputs → identical per-SB qindex sequence as phase 1). With
            // delta-q OFF this is (base_qindex, None) and `sb_base_rdmult ==
            // env.rdmult`, i.e. byte-identical to the prior CDEF-repack
            // behaviour. KB-58: this arm used to call ONLY the Variance-Boost
            // formula even when `perceptual_wavelet`/`perceptual_ai` selected
            // modes 2/3 — the repack then signaled a different qindex than the
            // search priced (and than C).
            let (sb_current_qindex, dq_rows) = if let Some(dq) = &env.deltaq {
                let sb_off = env.y_off(mi_row, mi_col);
                let adjusted = dq.sb_qindex(
                    env.src_y,
                    sb_off,
                    env.stride,
                    env.bd,
                    mi_row,
                    mi_col,
                    search_base_qindex,
                );
                search_base_qindex = adjusted;
                let rows = (
                    aom_dsp::quant::set_q_index(dq.quants, dq.deq, adjusted as usize, 0),
                    aom_dsp::quant::set_q_index(dq.quants, dq.deq, adjusted as usize, 1),
                    aom_dsp::quant::set_q_index(dq.quants, dq.deq, adjusted as usize, 2),
                );
                (adjusted, Some(rows))
            } else {
                (pack_cfg.base_qindex, None)
            };
            let sb_base_rdmult = delta_q_sb_rdmult(env, pick_cfg, sb_current_qindex);

            // Identical per-SB folds to pack_tile's (same inputs → same
            // values as phase 1 derived at this SB): the ALLINTRA rdmult
            // modifier and the INTERNAL_COST_UPD_SB cost refresh. The repack
            // runs at EVERY speed — it is the final bitstream emit, not a
            // CDEF-only pass — so the fold needs pack_tile's VBP guard too:
            // `encode_rd_sb`'s VAR_BASED_PARTITION arm leaves
            // `x->intra_sb_rdmult_modifier` at the per-SB reset 128
            // (encodeframe.c:1303), making `setup_block_rdmult`'s fold
            // identity. Only `av1_rd_pick_partition`'s SB root recomputes it
            // (partition_search.c:5715). Folding onto the delta-q-adjusted
            // `sb_base_rdmult` (== env.rdmult when off).
            let intra_modifier = if pick_cfg.allintra && !use_var_based_partition {
                let mi_w = MI_SIZE_WIDE_B[sb_size] as i32;
                let mi_h = MI_SIZE_HIGH_B[sb_size] as i32;
                let ref_off_y = env.y_off(mi_row, mi_col);
                let mb_to_right_edge = (env.mi_cols - mi_w - mi_col) * 4 * 8;
                let mb_to_bottom_edge = (env.mi_rows - mi_h - mi_row) * 4 * 8;
                let (var_min, var_max) = crate::partition_pick::log_sub_block_var(
                    env.src_y,
                    ref_off_y,
                    env.stride,
                    sb_size,
                    mb_to_right_edge,
                    mb_to_bottom_edge,
                    env.bd,
                );
                crate::partition_pick::intra_sb_rdmult_modifier(var_min, var_max)
            } else {
                128
            };
            // `av1_set_ssim_rdmult` at the SB-root node — identical fold to
            // phase 1 (same inputs → same value as the search derived for
            // this SB), then every leaf's `encode_b` re-folds via
            // `env.node_env` inside `encode_b_intra_dry` (KB-59).
            let sb_deltaq = env
                .deltaq
                .map(|dq| dq.with_sb_rdmult(mi_row, mi_col, sb_base_rdmult));
            let sb_rdmult = {
                let pre = match &env.ssim {
                    Some(sc) => crate::allintra_vis::ssim_fold_rdmult(
                        sc.factors,
                        sc.cols,
                        env.mi_cols,
                        env.mi_rows,
                        sb_size,
                        mi_row,
                        mi_col,
                        sb_base_rdmult,
                    ),
                    None => sb_deltaq.map_or(sb_base_rdmult, |dq| {
                        dq.node_rdmult(sb_size, mi_row, mi_col, sb_base_rdmult)
                    }),
                };
                crate::partition_pick::fold_intra_sb_rdmult(pre, intra_modifier)
            };
            let sb_ssim = env.ssim.map(|sc| crate::encode_sb::SsimRdmult {
                pre_rdmult: sb_base_rdmult,
                intra_modifier,
                ..sc
            });
            // KB-12: allintra speed >= 9 flips coeff/mode_cost_upd_level to
            // INTERNAL_COST_UPD_SBROW framesize-INdependently
            // (speed_features.c:593-594), and the framesize-DEPENDENT pass
            // then demotes it to INTERNAL_COST_UPD_OFF -- but ONLY below 4k
            // (:648-651, `if (!is_4k_or_larger)`). KB-32 root #2: the port
            // hardcoded OFF at speed 9, dropping the per-SB-ROW refresh on
            // every 4k+ frame. INTERNAL_COST_UPD_SB (speeds 0-8) refreshes at
            // every SB; SBROW refreshes at the tile's first column only
            // (`skip_cost_update`'s `mi_col != tile_info->mi_col_start` early
            // return, encodeframe_utils.c:1564) and the row carries it.
            let refresh = if !(pick_cfg.allintra && pick_cfg.speed >= 9) {
                true // INTERNAL_COST_UPD_SB
            } else if pick_cfg.fs_sf.is_4k_or_larger {
                c == 0 // INTERNAL_COST_UPD_SBROW
            } else {
                false // INTERNAL_COST_UPD_OFF
            };
            if refresh {
                row_real = Some(crate::real_costs::derive_real_costs_for_tile(
                    kf,
                    pick_cfg.enable_filter_intra,
                    Some((
                        &pack_tile_ctx.search_palette_y_mode,
                        &pack_tile_ctx.search_palette_y_size,
                        &pack_tile_ctx.search_tx_size,
                    )),
                    inter_cdfs.as_deref(),
                    pack_tile_ctx.search_chroma_coeff.as_deref(),
                ));
            }
            let sb_real: Option<&crate::real_costs::RealCosts> = row_real.as_ref();
            // Variance-Boost delta-q per-SB quantizer rows (None = identity when
            // delta-q is off — env.rows_* — so speeds 0-9 stay byte-unchanged).
            let sb_env = if let Some(sb_real) = &sb_real {
                SbEncodeEnv {
                    rdmult: sb_rdmult,
                    ssim: sb_ssim,
                    deltaq: sb_deltaq,
                    coeff_costs_y: &sb_real.coeff_costs_y,
                    coeff_costs_uv: &sb_real.coeff_costs_uv,
                    tx_type_costs: &sb_real.tx_type_costs_y,
                    txfm_partition_costs: sb_real.txfm_partition_costs,
                    rows_y: dq_rows.as_ref().map(|r| &r.0).unwrap_or(env.rows_y),
                    rows_u: dq_rows.as_ref().map(|r| &r.1).unwrap_or(env.rows_u),
                    rows_v: dq_rows.as_ref().map(|r| &r.2).unwrap_or(env.rows_v),
                    ..*env
                }
            } else {
                SbEncodeEnv {
                    rdmult: sb_rdmult,
                    ssim: sb_ssim,
                    deltaq: sb_deltaq,
                    rows_y: dq_rows.as_ref().map(|r| &r.0).unwrap_or(env.rows_y),
                    rows_u: dq_rows.as_ref().map(|r| &r.1).unwrap_or(env.rows_u),
                    rows_v: dq_rows.as_ref().map(|r| &r.2).unwrap_or(env.rows_v),
                    ..*env
                }
            };

            // The same superblock-root LR interleave `pack_tile_lr` writes
            // (see this function's docs): every restoration unit whose corner
            // falls inside this SB, per plane, BEFORE the partition symbol.
            if let Some(lr) = lr {
                for plane in 0..lr.num_planes {
                    if lr.cfg.frame_restoration_type[plane] == LR_RESTORE_NONE {
                        continue;
                    }
                    if let Some((rc0, rc1, rr0, rr1)) = lr_corners_in_sb(
                        &lr.cfg, plane, env.ss_x, env.ss_y, mi_row, mi_col, sb_mi, sb_mi,
                    ) {
                        let (hu, _) = lr.cfg.plane_units(plane, env.ss_x, env.ss_y);
                        for rr in rr0..rr1 {
                            for rc in rc0..rc1 {
                                let runit_idx = (rc + rr * hu) as usize;
                                write_lr_unit(
                                    enc,
                                    &lr.units[plane][runit_idx],
                                    lr.cfg.frame_restoration_type[plane],
                                    plane,
                                    &mut lr_refs,
                                    &mut kf.switchable_restore,
                                    &mut kf.wiener_restore,
                                    &mut kf.sgrproj_restore,
                                    pack_cfg.allow_update_cdf,
                                );
                            }
                        }
                    }
                }
            }

            let mut cfl_pack = CflCtx::new(env.ss_x as i32, env.ss_y as i32);
            let tree = &mut trees[(r * n_sb_cols + c) as usize];
            pack_sb(
                enc,
                &sb_env,
                pack_cfg,
                kf,
                &mut kfs,
                &mut pack_tile_ctx,
                &mut nbr,
                &grid,
                recon_y,
                recon_u,
                recon_v,
                &mut cfl_pack,
                tree,
                mi_row,
                mi_col,
                sb_size,
                sb_current_qindex,
                inter_cdfs.as_deref_mut(),
            );
            if env.deltaq.is_some_and(|dq| dq.objective.is_some()) && inter_cdfs.is_some() {
                search_base_qindex = kfs.current_base_qindex;
            }
        }
        if let Some(s) = stop {
            s.advance(n_sb_cols as u64);
        }
    }
    Ok(())
}

/// Encoder tokenization adapts all U transforms before all V transforms.
/// The bitstream interleaves U and V by 64x64 luma units. Once these orders
/// diverge, keep the search CDFs separate for the rest of the tile.
fn update_search_chroma_coeffs(
    tile: &mut TileCtxState,
    kf: &KfFrameContext,
    env: &SbEncodeEnv,
    out: &crate::encode_sb::LeafEncodeOut,
) {
    if tile.search_chroma_coeff.is_none() {
        if MI_SIZE_WIDE_B[out.bsize].max(MI_SIZE_HIGH_B[out.bsize]) <= 16 {
            return;
        }
        tile.search_chroma_coeff = Some(kf.coeff.clone());
    }
    let cdfs = tile.search_chroma_coeff.as_mut().unwrap();
    let tx_size = av1_get_tx_size_uv(out.bsize, env.lossless, env.ss_x, env.ss_y);
    for plane in [&out.u, &out.v].into_iter().flatten() {
        for txb in plane.txbs.iter() {
            aom_dsp::txb::adapt_chroma_coeffs_txb(
                cdfs,
                txb.qcoeff(),
                usize::from(txb.eob),
                tx_size,
                txb.tx_type,
                txb.txb_skip_ctx,
                txb.dc_sign_ctx,
            );
        }
    }
}

/// Write inter residuals in 64x64 chunks, interleaving the planes.
#[allow(clippy::too_many_arguments)]
fn pack_inter_coefficients(
    enc: &mut OdEcEnc,
    kf: &mut KfFrameContext,
    cfg: &PackCfg,
    env: &SbEncodeEnv,
    winner: &LeafWinner,
    out: &crate::encode_sb::LeafEncodeOut,
    mut tx_type_counts: Option<&mut crate::tx_type_probs::TxTypeTable>,
) {
    let bsize = out.bsize;
    let (mi_row, mi_col) = (out.mi_row, out.mi_col);
    let (mi_w, mi_h) = (MI_SIZE_WIDE_B[bsize], MI_SIZE_HIGH_B[bsize]);
    if aom_dsp::trace_on!(aom_dsp::trace::Trace::IbcCoeff) {
        aom_dsp::trace_out!(
            "[ibc-coeff] mi({mi_row},{mi_col}) bs={bsize} ytxbs={} utxbs={:?} vtxbs={:?} itx={:?}",
            out.y.txbs.len(),
            out.u.as_ref().map(|u| u.txbs.len()),
            out.v.as_ref().map(|v| v.txbs.len()),
            winner.inter_tx_size
        );
    }
    // INTER (intrabc) coefficients: `write_tokens_b`'s inter arm
    // (bitstream.c:1444-1471) — 64x64-chunk outer in LUMA mi units, planes
    // INTERLEAVED per chunk, each plane's sub-walk being
    // `write_inter_txb_coeff` (:1395) over `get_vartx_max_txsize` units.
    // Luma descends the `inter_tx_size` quadtree (pack_txb_tokens); chroma
    // is UNIFORM. The re-encode produced each plane's txbs in exactly this
    // order, so per-plane cursors consume them in lockstep.
    let uv_tx = av1_get_tx_size_uv(bsize, env.lossless, env.ss_x, env.ss_y);
    let (max_bw, max_bh, _mb_to_right, _mb_to_bottom) = crate::tx_search::max_block_units(
        env.mi_cols,
        env.mi_rows,
        mi_col,
        mi_row,
        mi_w as i32,
        mi_h as i32,
        TXS_W[0] * mi_w, // block_size_wide[bsize] = 4 * mi_w
        TXS_H[0] * mi_h,
        0,
        0,
    );
    let mu_w = MI_SIZE_WIDE_B[12].min(mi_w);
    let mu_h = MI_SIZE_HIGH_B[12].min(mi_h);
    // `get_vartx_max_txsize` (blockd.h:1452): TX_4X4 at lossless, so
    // `pack_txb_tokens` never descends — the txb write order is a flat
    // raster, matching the re-encode walk and every conforming decoder.
    let max_tx = if env.lossless {
        0 // TX_4X4
    } else {
        crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[bsize]
    };
    let (bkw, bkh) = (
        crate::var_tx::TX_SIZE_WIDE_UNIT[max_tx],
        crate::var_tx::TX_SIZE_HIGH_UNIT[max_tx],
    );
    let (utxw_u, utxh_u) = (TXS_W[uv_tx] >> 2, TXS_H[uv_tx] >> 2);
    let (mut yc, mut uc, mut vc) = (0usize, 0usize, 0usize);
    let has_uv = out.u.is_some();
    let plane_bsize_pack =
        aom_dsp::entropy::partition::get_plane_block_size(bsize, env.ss_x, env.ss_y);
    let (cvis_w, cvis_h, _, _) = crate::tx_search::max_block_units(
        env.mi_cols,
        env.mi_rows,
        mi_col,
        mi_row,
        mi_w as i32,
        mi_h as i32,
        crate::tx_search::BLK_W_B[plane_bsize_pack],
        crate::tx_search::BLK_H_B[plane_bsize_pack],
        env.ss_x,
        env.ss_y,
    );
    // `write_inter_txb_coeff`'s per-PLANE chunk extent (bitstream.c:1414-1421).
    // C recomputes `mu_blocks_{wide,high}` from the CHROMA-plane 64x64 unit
    // (`get_plane_block_size(BLOCK_64X64, ss)` = BLOCK_32X32 at 4:2:0, so 8
    // mi units) and offsets by `row >> ss_y` — it does NOT subsample the
    // LUMA chunk bound. Those differ exactly when the luma block spans ONE
    // mi unit in a subsampled dimension (BLOCK_4X4 / 4X8 / 8X4 / 4X16 /
    // 16X4 at 4:2:0): `(row + mu_h) >> ss_y` truncates 1 >> 1 to 0, so the
    // chroma loop ran ZERO times and the block's U/V `all_zero` symbols were
    // never written — a bitstream desync against every conforming decoder
    // (KB-29). The `.min(cvis_*)` frame-edge clamp stands in for
    // `pack_txb_tokens`'s `blk_row >= max_block_high(plane)` early return
    // (equivalent on a raster over a rectangle) and is <= the plane-bsize
    // extent `num_4x4_{w,h}` C clamps to, so it subsumes that bound too.
    let mu_w_c =
        MI_SIZE_WIDE_B[aom_dsp::entropy::partition::get_plane_block_size(12, env.ss_x, env.ss_y)];
    let mu_h_c =
        MI_SIZE_HIGH_B[aom_dsp::entropy::partition::get_plane_block_size(12, env.ss_x, env.ss_y)];
    let mut row = 0usize;
    while row < mi_h {
        let mut col = 0usize;
        while col < mi_w {
            // plane 0 (Y): the var-tx quadtree over this chunk's units.
            let uh = (row + mu_h).min(mi_h);
            let uw = (col + mu_w).min(mi_w);
            let mut br = row;
            while br < uh {
                let mut bc = col;
                while bc < uw {
                    pack_vartx_txb(
                        enc,
                        kf,
                        cfg,
                        env,
                        winner,
                        &out.y.txbs,
                        &mut yc,
                        br,
                        bc,
                        max_tx,
                        max_bw,
                        max_bh,
                        mi_row,
                        mi_col,
                        tx_type_counts.as_deref_mut(),
                    );
                    bc += bkw;
                }
                br += bkh;
            }
            // planes 1/2: uniform uv tx over the subsampled chunk.
            if has_uv {
                let cuh = ((row >> env.ss_y) + mu_h_c).min(cvis_h);
                let cuw = ((col >> env.ss_x) + mu_w_c).min(cvis_w);
                for (plane, cursor) in [(1usize, &mut uc), (2usize, &mut vc)] {
                    let txbs = if plane == 1 {
                        &out.u.as_ref().unwrap().txbs
                    } else {
                        &out.v.as_ref().unwrap().txbs
                    };
                    let mut cbr = row >> env.ss_y;
                    while cbr < cuh {
                        let mut cbc = col >> env.ss_x;
                        while cbc < cuw {
                            // A cursor that runs past the re-encode's txb
                            // list means the pack walk and the recon walk
                            // disagree on the plane's txb count — the
                            // KB-29 desync shape. Fail loudly rather than
                            // silently emitting a short block.
                            assert!(
                                *cursor < txbs.len(),
                                "intrabc coeff pack: plane {plane} txb cursor {} past the \
                                 re-encoded txb list ({}) at mi=({mi_row},{mi_col}) \
                                 bsize={bsize}",
                                *cursor,
                                txbs.len()
                            );
                            write_one_txb_inter(
                                enc,
                                kf,
                                cfg,
                                env,
                                &txbs[*cursor],
                                uv_tx,
                                plane,
                                mi_row,
                                mi_col,
                                bsize,
                                tx_type_counts.as_deref_mut(),
                            );
                            *cursor += 1;
                            cbc += utxw_u;
                        }
                        cbr += utxh_u;
                    }
                }
            }
            col += mu_w;
        }
        row += mu_h;
    }
    // Every txb the re-encode produced must have been written: a leftover
    // is the KB-29 shape (the pack's chunk extent under-covering the
    // plane), which desyncs every conforming decoder.
    assert!(
        out.u.as_ref().is_none_or(|u| uc == u.txbs.len())
            && out.v.as_ref().is_none_or(|v| vc == v.txbs.len()),
        "intrabc coeff pack left chroma txbs unwritten at mi=({mi_row},{mi_col}) \
         bsize={bsize}: U {uc}/{:?} V {vc}/{:?}",
        out.u.as_ref().map(|u| u.txbs.len()),
        out.v.as_ref().map(|v| v.txbs.len()),
    );
}

/// `pack_txb_tokens` (bitstream.c) LUMA descent: recurse the `inter_tx_size`
/// quadtree and write each leaf's coefficients, consuming `txbs` in the same
/// depth-first order [`crate::encode_sb::encode_b_intra_dry`]'s intrabc COEFF
/// arm produced them.
#[allow(clippy::too_many_arguments)]
fn pack_vartx_txb(
    enc: &mut OdEcEnc,
    kf: &mut KfFrameContext,
    cfg: &PackCfg,
    env: &SbEncodeEnv,
    winner: &LeafWinner,
    txbs: &[TxbEncode],
    cursor: &mut usize,
    blk_row: usize,
    blk_col: usize,
    tx_size: usize,
    max_blocks_wide: usize,
    max_blocks_high: usize,
    wmi_row: i32,
    wmi_col: i32,
    mut tx_type_counts: Option<&mut crate::tx_type_probs::TxTypeTable>,
) {
    if blk_row >= max_blocks_high || blk_col >= max_blocks_wide {
        return;
    }
    let idx = crate::var_tx::get_txb_size_index(winner.bsize, blk_row, blk_col);
    let plane_tx_size = winner.inter_tx_size[idx];
    if tx_size == plane_tx_size {
        // Same loud-fail contract as the chroma cursor in `pack_leaf`: running
        // past the re-encode's txb list means the pack walk and the recon walk
        // disagree, which silently emits a short block and desyncs every
        // conforming decoder (KB-29).
        assert!(
            *cursor < txbs.len(),
            "intrabc coeff pack: luma txb cursor {} past the re-encoded txb list ({}) at \
             blk=({blk_row},{blk_col}) tx_size={tx_size}",
            *cursor,
            txbs.len()
        );
        write_one_txb_inter(
            enc,
            kf,
            cfg,
            env,
            &txbs[*cursor],
            tx_size,
            0,
            wmi_row,
            wmi_col,
            winner.bsize,
            tx_type_counts,
        );
        *cursor += 1;
        return;
    }
    let sub_txs = crate::var_tx::SUB_TX_SIZE_MAP[tx_size];
    let bsw = crate::var_tx::TX_SIZE_WIDE_UNIT[sub_txs];
    let bsh = crate::var_tx::TX_SIZE_HIGH_UNIT[sub_txs];
    let row_end = crate::var_tx::TX_SIZE_HIGH_UNIT[tx_size].min(max_blocks_high - blk_row);
    let col_end = crate::var_tx::TX_SIZE_WIDE_UNIT[tx_size].min(max_blocks_wide - blk_col);
    let mut row = 0usize;
    while row < row_end {
        let mut col = 0usize;
        while col < col_end {
            pack_vartx_txb(
                enc,
                kf,
                cfg,
                env,
                winner,
                txbs,
                cursor,
                blk_row + row,
                blk_col + col,
                sub_txs,
                max_blocks_wide,
                max_blocks_high,
                wmi_row,
                wmi_col,
                tx_type_counts.as_deref_mut(),
            );
            col += bsw;
        }
        row += bsh;
    }
}

fn record_tx_type(counts: &mut crate::tx_type_probs::TxTypeTable, txb: &TxbEncode, tx_size: usize) {
    if txb.eob != 0 {
        counts[tx_size][txb.tx_type] += 1;
    }
}

/// [`write_one_txb`]'s INTER twin: the tx-type symbol rides the
/// `inter_ext_tx_cdf[eset][square_tx_size]` region (bitstream.c:832-836) and
/// `write_coeffs_txb_full` gets `is_inter = true` (which also selects the inter
/// ext-tx SET). Chroma writes no tx-type symbol at all.
#[allow(clippy::too_many_arguments)]
fn write_one_txb_inter(
    enc: &mut OdEcEnc,
    kf: &mut KfFrameContext,
    cfg: &PackCfg,
    env: &SbEncodeEnv,
    txb: &TxbEncode,
    tx_size: usize,
    plane: usize,
    wmi_row: i32,
    wmi_col: i32,
    wbsize: usize,
    tx_type_counts: Option<&mut crate::tx_type_probs::TxTypeTable>,
) {
    if let Some(counts) = tx_type_counts {
        record_tx_type(counts, txb, tx_size);
    }
    if aom_dsp::trace_on!(aom_dsp::trace::Trace::Ctxb) {
        aom_dsp::trace_out!(
            "[wtxb] mi({wmi_row},{wmi_col}) bs={wbsize} plane={plane} eob={} tsc={} dsc={} tx={tx_size}",
            txb.eob,
            txb.txb_skip_ctx,
            txb.dc_sign_ctx
        );
    }
    let plane_type = usize::from(plane > 0);
    let mut dummy = [0u16; 8];
    let ext_tx_cdf: &mut [u16] = if plane_type == 0 {
        let d = aom_dsp::txb::ext_tx_derive(
            tx_size,
            true, // is_inter
            env.reduced_tx_set_used,
            txb.tx_type,
            false,
            0,
            0,
        );
        if d.eset > 0 {
            &mut kf.inter_ext_tx[d.eset as usize][d.square as usize]
        } else {
            &mut dummy[..]
        }
    } else {
        &mut dummy[..]
    };
    write_coeffs_txb_full(
        enc,
        &mut kf.coeff,
        ext_tx_cdf,
        txb.qcoeff(),
        txb.eob as usize,
        tx_size,
        txb.tx_type,
        plane_type,
        txb.txb_skip_ctx,
        txb.dc_sign_ctx,
        cfg.allow_update_cdf,
        true, // is_inter
        env.reduced_tx_set_used,
        false,
        0,
        0,
        cfg.signal_gate,
    );
}
