//! `encode_sb` / `encode_b` (av1/encoder/partition_search.c:1581/1419) — the
//! partition-tree walk that re-encodes a PICKED tree's winners, at
//! `DRY_RUN_NORMAL` semantics: the pass `av1_rd_pick_partition` runs on the
//! winner subtree below SB level (`should_do_dry_run_encode_for_current_block`,
//! partition_search.c:5556) so siblings and parents see the winner's
//! reconstruction and contexts.
//!
//! # `encode_b` at DRY_RUN for a KEY intra leaf (verified against the C)
//!
//! `encode_b` (:1419): `av1_set_offsets_without_segment_id` (geometry +
//! neighbour flags + the tile-level context pointers) -> `setup_block_rdmult`
//! (GOOD/KEY/NO_AQ: constant `cpi->rd.RDMULT`; ALLINTRA: the per-SB
//! `intra_sb_rdmult_modifier` fold, `>>7`, floor 1 — partition_search.c:652,
//! set at the SB root from `log_sub_block_var` :5710) -> `mbmi->partition =
//! partition` -> `av1_update_state` (:176, encodeframe_utils.c): install the
//! winner `ctx->mic` into the mi grid, point `xd->tx_type_map` at the
//! BLOCK-LOCAL winner map (`stride = mi_size_wide[bsize]`; the frame-level
//! copy happens ONLY at `!dry_run`), adopt the pick ctx's coefficient
//! buffers; segmentation/AQ arms all off in the envelope -> `encode_superblock`
//! -> [`!dry_run` ONLY: cb offsets, delta-q state, `update_stats` symbol
//! counts — the pack stage] -> rdmult restore.
//!
//! `encode_superblock` (:395), intra arm, at ANY dry_run:
//! 1. `xd->cfl.store_y = store_cfl_required(cm, xd)` — the NON-rdo gate
//!    ([`store_cfl_required`]): monochrome -> 0; `!is_chroma_ref` -> 1
//!    (ALWAYS store — a later chroma-ref sibling may pick CfL);
//!    else `!is_inter && uv_mode == UV_CFL_PRED`.
//! 2. `av1_encode_intra_block_plane(plane, dry_run, optimize_seg_arr[seg])`
//!    for ALL planes ([`encode_intra_block_plane_y`] +
//!    [`encode_intra_block_plane_uv`]; the chroma arms early-return when
//!    `!is_chroma_ref`).
//! 3. lossless-segment skip force + palette: envelope-excluded (no
//!    segmentation; palette off).
//! 4. `av1_update_intra_mb_txb_context` (encodetxb.c:871): per plane a
//!    `foreach_txb` walk at `av1_get_tx_size(plane)`; at DRY_RUN both
//!    visitors (`av1_update_and_record_txb_context` / `av1_record_txb_context`
//!    — `allow_update_cdf` selects, but their OUTPUT_ENABLED block is the
//!    only difference) reduce to: `tx_type = av1_get_tx_type` (Y: the map
//!    read AFTER the encode's eob-0 DCT resets; UV: the uv-mode arm) ->
//!    `cul_level = av1_get_txb_entropy_context(qcoeff, scan, eob)` ->
//!    `av1_set_entropy_contexts` — the TILE-LEVEL entropy-context stamp
//!    (edge-clipped in general; full-footprint for interior blocks). This is
//!    the stamp sibling RD walks load via `av1_get_entropy_contexts`.
//!    At OUTPUT_ENABLED it ADDS the coefficient-CDF adaptation + tcoeff
//!    recording + `update_tx_type_count` (plane-0 ext-tx CDF) — the pack
//!    stage, NOT ported here.
//! 5. `!dry_run` ONLY: the tx-size CDF count/update block — pack stage.
//! 6. At ANY dry_run (the `else` of the inter vartx-context arm): intra
//!    `mbmi->tx_size = (bsize > BLOCK_4X4) ? tx_size : TX_4X4` (a no-op for
//!    picked winners) + `set_txfm_ctxs(tx_size, mi_w, mi_h, 0, xd)` — the
//!    above/left TXFM-context stamp (`tx_size_wide/high` bytes) that later
//!    blocks' `get_tx_size_context` reads.
//! 7. `cfl_store_block` (:583): `is_inter && !is_chroma_ref` — dead for
//!    intra (intra !chroma-ref blocks store per-txb inside the plane-0 walk
//!    via `store_y == CFL_ALLOWED`).
//!
//! `encode_sb` (:1581): out-of-frame/invalid-subsize outs; [`!dry_run` ONLY:
//! the partition-CDF update at partition roots with rows+cols — pack stage];
//! the partition switch (NONE -> `encode_b`; SPLIT -> 4 recursive
//! `encode_sb`; HORZ -> `encode_b(subsize, HORZ)` at the origin + [`mi_row +
//! hbs < mi_rows`:] `encode_b` at `(mi_row + hbs, mi_col)` (:1637-1644);
//! VERT -> the mirrored column pair (:1629-1636); AB/4-way sequences for
//! those tree types); then ALWAYS `update_ext_partition_context` (the
//! partition-context stamp; ported in aom-entropy). The rect leaves receive
//! `partition = PARTITION_HORZ/VERT` — `mbmi->partition` feeds the
//! `has_top_right`/`has_bottom_left` availability tables (reconintra.c:182/
//! 367 branch only on VERT_A/VERT_B, so HORZ/VERT read the default table;
//! threaded for exactness + the AB stage).
//!
//! # Scope
//!
//! NONE + SPLIT + HORZ + VERT tree shapes (4 of 10 partition types —
//! matching the ported partition search slice; the AB/4-way `encode_b`
//! sequences are mechanical extensions of the same leaf composition). KEY
//! intra leaves, interior blocks, no segmentation, non-lossless-segment
//! envelope, block sizes <= 64x64. MISSING: AB/4-way tree shapes; the
//! OUTPUT_ENABLED adds (partition/coeff/tx-size CDF adaptation, tcoeff
//! recording, cb offsets — the pack stage, documented per step above);
//! frame-edge clipped walks (the rect arms carry the C's sub-1 frame-bound
//! guards but interior fixtures never take them); SB128.
//!
//! > **SCOPE NOTE, added 2026-08-03.** That MISSING list is a landing-time
//! > snapshot of the FIXTURES this module was first exercised on, not of the
//! > encoder. AB/4-way trees, frame-edge/partial superblocks (KB-13, KB-23,
//! > KB-25), SB128 (`aom-bench/tests/sb128_e2e.rs`) and coded-lossless (KB-5,
//! > 52/52 cells) are all byte-gated against real `aomenc` today. The
//! > OUTPUT_ENABLED half genuinely does live in [`crate::pack`] — that part of
//! > the sentence is a module boundary, not a gap. If you extend this list, date
//! > it (playbook §9).

use crate::encode_intra::{
    EncodeIntraPlaneOutcome, EncodeIntraYEnv, TrellisOptType, UvEncodeParams, UvWinner,
    encode_intra_block_plane_uv, encode_intra_block_plane_y,
};
use crate::encode_intra::{TxbEncode, TxbsVec};
use crate::intra_uv_rd::{UV_CFL_PRED, UvRdEnv, av1_get_tx_size_uv, is_chroma_reference};
use crate::partition::PartRdStats;
use crate::tx_search::{MI_SIZE_HIGH_B, MI_SIZE_WIDE_B, TXS_H, TXS_W, max_block_units};
use aom_dsp::entropy::partition::{
    PALATTE_BSIZE_CTXS, PALETTE_Y_MODE_CONTEXTS, get_plane_block_size, update_ext_partition_context,
};
use aom_dsp::intra::cfl::CflCtx;
use aom_dsp::txb::{CoeffCostSet, get_txb_ctx, txb_entropy_context};

/// `store_cfl_required` (cfl.h:38) — the NON-rdo `store_y` gate of
/// `encode_superblock`, intra arm (`is_inter_block == 0`).
pub fn store_cfl_required(monochrome: bool, is_chroma_ref: bool, uv_mode: usize) -> bool {
    if monochrome {
        return false;
    }
    if !is_chroma_ref {
        // Always store luma: the corresponding chroma-ref block may use CfL.
        return true;
    }
    uv_mode == UV_CFL_PRED
}

/// The tile-level context arrays the dry-run walk stamps (the
/// `RD_SEARCH_MACROBLOCK_CONTEXT`-visible state + what
/// `av1_get_entropy_contexts` / `partition_plane_context` /
/// `get_tx_size_context` read for later blocks). `above_*` are tile-width
/// arrays indexed by ABSOLUTE `mi_col` (`>> ss_x` for chroma entropy);
/// `left_*` are the per-SB-strip 32-entry arrays indexed
/// `mi_row & MAX_MIB_MASK` (`>> ss_y` for chroma entropy).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileCtxState {
    /// The motion cost scale left by the last mode search. Partition context
    /// restoration leaves this macroblock field intact.
    pub(crate) motion_error_per_bit: std::cell::Cell<Option<i32>>,
    /// Search chroma coefficient CDFs after plane-major tokenization
    /// diverges from the writer's transform-unit order.
    pub(crate) search_chroma_coeff: Option<Vec<u16>>,
    /// KB-41 root #9 — the SEARCH-side copies of `palette_y_mode_cdf` /
    /// `palette_y_size_cdf`. C's search costs are refilled per SB from
    /// `xd->tile_ctx`, which the ENCODE pass adapts through `update_stats`;
    /// `av1_sum_intra_stats` returns before its palette update for a block
    /// that is not a chroma reference (`if (!xd->is_chroma_ref) return`,
    /// encodeframe_utils.c:490), so the 16x4/4x16/4x8/8x4/4x4 DC blocks whose
    /// Y-palette flag the bitstream writer DOES code never touch the search
    /// ctx. The pack's `kf` is the writer/decoder ctx (adapted for every coded
    /// flag); these shadows follow update_stats' chroma-ref gate and feed the
    /// per-SB `derive_real_costs` instead. Seeded from the tile's frame-init
    /// `kf` (`seed_search_palette`).
    pub search_palette_y_mode: [[[u16; 3]; PALETTE_Y_MODE_CONTEXTS]; PALATTE_BSIZE_CTXS],
    pub search_palette_y_size: [[u16; 8]; PALATTE_BSIZE_CTXS],
    /// KB-41 root #12 — the SEARCH-side copy of `tx_size_cdf`. C's search
    /// runs every allintra frame at `TX_MODE_SELECT` (`tx_size_search_methods
    /// [level 0][DEFAULT_EVAL]` = USE_FULL_RD; `av1_rd_pick_intra_mode_sb`
    /// resets to DEFAULT_EVAL before `encode_b`), so `update_stats` adapts
    /// `tile_ctx->tx_size_cdf` for EVERY coded intra block that signals a tx
    /// size (partition_search.c:510-527) — and only AFTER the tiles, when no
    /// block split its transform (`txb_split_count == 0`), does the frame's
    /// `tx_mode` flip to TX_MODE_LARGEST (encodeframe.c:2797-2799), which is
    /// what the writer/decoder ctx `kf` sees: no symbol coded, no adaptation.
    /// The per-SB `derive_real_costs` reads THIS table so the search's
    /// tx-size costs (live in the winner-mode re-eval, `intra_block_yrd`)
    /// drift exactly as C's do. Seeded from `kf` (`seed_search_palette`).
    pub search_tx_size: [[[u16; 4]; aom_dsp::entropy::partition::TX_SIZE_CONTEXTS];
        aom_dsp::entropy::partition::MAX_TX_CATS],
    pub above_ectx: [Vec<i8>; 3],
    pub left_ectx: [[i8; 32]; 3],
    pub above_pctx: Vec<i8>,
    pub left_pctx: [i8; 32],
    pub above_tctx: Vec<u8>,
    pub left_tctx: [u8; 32],
    /// `x->pixel_gradient_info` + `x->is_sb_gradient_cached` (block.h) — the
    /// per-SB Sobel/bin tables `produce_gradients_for_sb` fills once per SB
    /// (encodeframe.c:1322) and every `collect_hog_data` reuses. The port
    /// fills each slot lazily on the SB's first hog call; the tables are a
    /// pure function of the source plane, so lazy-vs-eager is byte-inert.
    /// `RefCell` because the partition walk threads `&TileCtxState`; the
    /// borrow never spans a call that can re-enter it.
    pub hog_grad: std::cell::RefCell<crate::hog::HogGradCache>,
    /// `x->src_var_info_of_4x4_sub_blocks` (encodeframe.c) — the per-SB
    /// source-variance cache C `aom_calloc`s once per superblock
    /// (`init_src_var_info_of_4x4_sub_blocks`) and shares across every leaf
    /// of that SB. Keyed by `(sb_r, sb_c)` and re-initialised when the key
    /// (or size) changes; living on the per-tile ctx makes it frame-scoped
    /// by construction (a TLS pool keyed on SB coords alone silently served
    /// the previous frame's entries to a same-thread next encode). Entries
    /// are pure functions of source pixels at a position, so reuse within
    /// the SB is value-identical. Same `RefCell` discipline as `hog_grad`.
    pub var_cache: std::cell::RefCell<SbVarCache>,
}

/// The `(sb_r, sb_c)` key + entry vec behind [`TileCtxState::var_cache`]
/// (`Block4x4VarInfo` carries an `f64`, so a bare tuple would break
/// `TileCtxState`'s `Eq` derive — the wrapper holds the impl here).
#[derive(Clone, Debug, Default)]
pub struct SbVarCache {
    pub sb: (i32, i32),
    pub entries: Vec<crate::intra_rd::Block4x4VarInfo>,
}

impl PartialEq for SbVarCache {
    fn eq(&self, other: &Self) -> bool {
        self.sb == other.sb && self.entries == other.entries
    }
}
impl Eq for SbVarCache {}

/// `ALIGN_POWER_OF_TWO(mi_cols, MAX_MIB_SIZE_LOG2)` (aom_ports/mem.h:68;
/// `MAX_MIB_SIZE_LOG2` = 5): round the tile MI width up to a whole superblock
/// (a 32-mi multiple — the COMPILE-TIME max SB, 128px, used unconditionally by
/// `av1_alloc_above_context_buffers` regardless of the frame's actual SB size).
/// The above-context arrays are allocated to this width (alloccommon.c:414-448)
/// so a partial edge superblock — whose full-extent context save/restore covers
/// a straddling `BLOCK_64X64` candidate reaching past `mi_cols` to the SB
/// boundary — stays in bounds. `mi_cols` alone under-allocates and the search's
/// `save_context` panics on the first frame whose width is not a whole number
/// of superblocks (e.g. 196px -> mi_cols=50, aligned=64).
pub fn aligned_mi_cols(mi_cols: usize) -> usize {
    const MAX_MIB_SIZE_LOG2: usize = 5;
    (mi_cols + (1 << MAX_MIB_SIZE_LOG2) - 1) & !((1usize << MAX_MIB_SIZE_LOG2) - 1)
}

impl TileCtxState {
    /// Seed the search-side palette CDF shadows from the tile's frame-init
    /// context (they equal `kf`'s tables until the first non-chroma-ref DC
    /// block is coded; see the field docs).
    pub fn seed_search_palette(&mut self, kf: &aom_dsp::entropy::partition::KfFrameContext) {
        self.search_palette_y_mode = kf.palette_y_mode;
        self.search_palette_y_size = kf.palette_y_size;
        self.search_tx_size = kf.tx_size;
    }
    /// Zeroed contexts for a tile of `mi_cols` (the av1_zero tile init). The
    /// ABOVE arrays are sized to [`aligned_mi_cols`] (a whole-SB multiple), NOT
    /// bare `mi_cols`, matching `av1_alloc_above_context_buffers`
    /// (alloccommon.c:414) so a frame-edge partial superblock's context
    /// save/restore never overruns the array. The LEFT arrays are per-SB-strip
    /// (32 = `MAX_MIB_SIZE`) and already whole-SB.
    pub fn zeroed(mi_cols: usize) -> Self {
        let aligned = aligned_mi_cols(mi_cols);
        TileCtxState {
            motion_error_per_bit: std::cell::Cell::new(None),
            search_chroma_coeff: None,
            search_palette_y_mode: [[[0; 3]; PALETTE_Y_MODE_CONTEXTS]; PALATTE_BSIZE_CTXS],
            search_palette_y_size: [[0; 8]; PALATTE_BSIZE_CTXS],
            search_tx_size: [[[0; 4]; aom_dsp::entropy::partition::TX_SIZE_CONTEXTS];
                aom_dsp::entropy::partition::MAX_TX_CATS],
            above_ectx: [vec![0; aligned], vec![0; aligned], vec![0; aligned]],
            left_ectx: [[0; 32]; 3],
            above_pctx: vec![0; aligned],
            left_pctx: [0; 32],
            // The C tile init memsets the txfm-context arrays to
            // tx_size_wide[TX_SIZES_LARGEST] == 64, NOT 0
            // (av1_zero_above_context / av1_zero_left_context;
            // aom_dsp::entropy::partition::TXFM_CTX_INIT).
            above_tctx: vec![aom_dsp::entropy::partition::TXFM_CTX_INIT; aligned],
            left_tctx: [aom_dsp::entropy::partition::TXFM_CTX_INIT; 32],
            hog_grad: std::cell::RefCell::new(crate::hog::HogGradCache::default()),
            var_cache: std::cell::RefCell::new(SbVarCache {
                sb: (-1, -1),
                entries: Vec::new(),
            }),
        }
    }
}

/// The picked winner of one leaf (`ctx->mic` + `ctx->tx_type_map` — what
/// `av1_update_state` installs before `encode_superblock`).
#[derive(Clone, Debug)]
pub struct LeafWinner {
    /// `mbmi->bsize` (must equal the tree position's subsize).
    pub bsize: usize,
    // Luma winner.
    pub mode: usize,
    pub angle_delta_y: i32,
    pub use_filter_intra: bool,
    pub filter_intra_mode: usize,
    /// `mbmi->tx_size` (the uniform luma winner size).
    pub tx_size: usize,
    /// Per-block LUMA intra edge filter type (`get_intra_edge_filter_type` on
    /// plane 0, reconintra.c:974) — 1 iff an available above/left neighbour is a
    /// SMOOTH luma mode (SMOOTH_PRED=9/SMOOTH_V=10/SMOOTH_H=11), else 0.
    /// Recomputed from the neighbour Y modes during the search (KB-2) and frozen
    /// onto the winner so the dry-run re-encode (`encode_b_intra_dry`, which has
    /// no grid) predicts LUMA with the SAME edge filter the search used. KB-2
    /// fixed only the search; this closes the luma RE-ENCODE gap (KB-6) — the
    /// exact luma analogue of `uv_edge_filter_type` (#26). Without it an angled
    /// luma leaf with a SMOOTH neighbour re-encodes with filter_type 0 instead of
    /// 1 → wrong residual → a per-txb eob flip in the coded bytes.
    pub luma_edge_filter_type: i32,
    // Chroma winner (read only when the leaf is a chroma reference).
    pub uv_mode: usize,
    pub angle_delta_uv: i32,
    pub cfl_alpha_idx: i32,
    pub cfl_alpha_signs: i32,
    /// Per-block chroma intra edge filter type (`get_intra_edge_filter_type`
    /// on the UV plane, reconintra.c:974) — 1 iff an available above/left
    /// chroma neighbour is a SMOOTH UV mode (9/10/11), else 0. Recomputed
    /// from the chroma neighbours' UV modes during the search (where the mode
    /// grid is live) and frozen onto the winner so the dry-run re-encode
    /// (`encode_b_intra_dry`, which has no grid) predicts chroma with the SAME
    /// edge filter the search's UV RD used. Replaces the frozen SB-level
    /// `SbEncodeEnv::filter_type` on the chroma re-encode path (the KB-2 luma
    /// fix's chroma analogue).
    pub uv_edge_filter_type: i32,
    /// The block-local winner tx_type_map (stride `mi_size_wide[bsize]`),
    /// mutated in place by the luma re-encode's eob-0 resets (the state
    /// `ctx->tx_type_map` holds after the walk).
    pub tx_type_map: Vec<u8>,
    /// `mbmi->palette_mode_info` (Y half) + the winning colour-index map —
    /// `Some` when the leaf's luma winner is palette mode (`mode` is DC_PRED
    /// then). Drives the re-encode's map-fill prediction AND the pack's
    /// palette syntax + colour-map tokens.
    pub palette_y: Option<crate::palette_search::PaletteYInfo>,
    /// The UV half (`palette_size[1]` + U/V colours + the chroma-plane map)
    /// — `Some` when the chroma winner is UV palette (`uv_mode` is
    /// UV_DC_PRED then).
    pub palette_uv: Option<crate::palette_search::PaletteUvInfo>,
    /// `mbmi->skip_txfm` (0 throughout the KEY intra path; may be 1 on an
    /// intrabc leaf whose RD picked the skip arm).
    pub skip_txfm: bool,
    /// Second motion vector of a compound skip block, in 1/8-pel units.
    pub skip_mode_second_mv: Option<(i32, i32)>,
    /// `ctx->skippable` from the prediction-mode search, used by partition pruning.
    pub skippable: bool,
    /// `mbmi->use_intrabc` — the leaf is an intra-block-copy block (screen
    /// content only, gated on `allow_intrabc`). When set, `mode`/`uv_mode` are
    /// DC_PRED/UV_DC_PRED (dead) and the block copies from the recon at the DV.
    pub use_intrabc: bool,
    /// `mbmi->inter_tx_size[16]` for a coded inter or IntraBC residual
    /// ([`crate::var_tx::VarTxResult::inter_tx_size`]). It drives the re-encode walk
    /// (`encode_block_inter`'s recursion, encodemb.c:495-533, which compares
    /// the walk's `tx_size` against `inter_tx_size[get_txb_size_index(..)]`)
    /// and the pack's `write_tx_size_vartx` (bitstream.c:1542-1552).
    pub inter_tx_size: [usize; 16],
    /// `mbmi->mv[0]` (1/8-pel, full-pel multiples of 8): the winning DV.
    pub dv_row: i32,
    pub dv_col: i32,
    /// The ref DV the mode-rate was computed against — the pack writes the
    /// signalled diff `dv - dv_ref` (`write_intrabc_info`).
    pub dv_ref_row: i32,
    pub dv_ref_col: i32,
    /// `is_inter_block(mbmi)` — the leaf is an INTER block in a P/B frame
    /// (distinct from `use_intrabc`, which is intra-frame block copy). When
    /// set, the pack takes `pack_inter_mode_mvs`' inter arm
    /// (`av1/encoder/bitstream.c:1092`) instead of the intra prediction modes,
    /// and the recon is built from the REFERENCE frame rather than predicted
    /// intra. INTER-ENCODE chunk 2.
    pub is_inter: bool,
    /// `mbmi->ref_frame[0]` — `LAST_FRAME` (1) throughout the §3 single-
    /// reference envelope; `INTRA_FRAME` (0) on a non-inter leaf.
    pub ref_frame0: i8,
    /// `mbmi->ref_frame[1]`, or `NONE_FRAME` (-1) for a single reference.
    pub ref_frame1: i8,
    /// `mbmi->mode` for an inter leaf (`NEARESTMV`/`NEARMV`/`GLOBALMV`/`NEWMV`,
    /// enums.h:337-349). Read only when `is_inter`; the intra `mode` field is
    /// dead then, exactly as C leaves it.
    pub inter_mode: i32,
    /// `mbmi->mv[0]` in 1/8-pel units. `(0, 0)` for the zero-MV target.
    pub mv_row: i32,
    pub mv_col: i32,
    /// The `mode_context` the inter mode rate was costed against
    /// (`av1_mode_context_analyzer` over `find_inter_mv_refs`' result). Frozen
    /// onto the winner so the pack writes `write_inter_mode` on the SAME
    /// context slices the RD priced — the search has the neighbour grid live,
    /// the pack re-walk does not.
    pub inter_mode_context: i32,
    /// Motion syntax captured with the prediction mode.
    pub motion: Option<crate::inter_pack::InterMotionSyntax>,
    /// `mbmi->interp_filters` (non-dual) for an inter leaf — the SEARCH-time
    /// switchable-filter winner ([`crate::interp_rd`]); never coded in the §3
    /// bitstream but stamped on the neighbour grid for later blocks'
    /// switchable-interp context. 0 on non-inter leaves.
    pub interp_filter: u8,
    /// The block's switchable motion mode, with the model for warped blocks.
    pub motion_mode: crate::inter_rd::BlockMotionMode,
    /// Already coded luma neighbors used by a shared sub-8x8 chroma predictor.
    pub sub8x8_chroma_motion: Option<crate::inter_pred_enc::Sub8x8ChromaMotion>,
    /// `ctx->rd_stats` (the PICK_MODE_CONTEXT's own raw mode-search RD,
    /// BEFORE any enclosing stage adds its partition-type `pt_cost` —
    /// `leaf_pick_sb_modes`'s own returned [`PartRdStats`], unconditionally
    /// stored here too). Needed by the AB `reuse_prev_rd_results_for_part_ab`
    /// mechanism (`pick_sb_modes`'s `rd_mode_is_ready` early-return copies
    /// exactly `ctx->rd_stats`, partition_search.c:854-861) — a NONE-leaf
    /// SPLIT child or a rect stage's sub-0 winner exposes this so a later AB
    /// sub-block at the SAME position/size can be seeded from it verbatim
    /// instead of re-searching under a different (tighter) budget.
    pub raw_rdstats: PartRdStats,
    /// The OUTPUT_ENABLED walk's own [`LeafEncodeOut`], retained by the
    /// search-side leaf encode so `pack_leaf` can REPLAY it (re-stamp the
    /// persistent entropy contexts + write the retained coefficient tokens)
    /// instead of re-running predict/transform/quantize/trellis — C's
    /// `write_modes_b` writes the `cb_coef_buff` coefficients the encode pass
    /// already produced rather than re-encoding. `Some` only for an ordinary
    /// intra leaf (`!is_inter && !use_intrabc`) that ran
    /// `encode_b_intra_dry` with `output_enabled = true`; every other winner
    /// leaves it `None` and the pack falls back to the re-encode. See
    /// pack.rs's module docs for the both-walks-identical invariant this
    /// replay rests on.
    ///
    /// Stored COMPACT ([`RetainedLeaf`]): the pack reads only `tx_type`,
    /// `eob`, the three ctx bytes and `qcoeff` of each txb, so the retained
    /// form keeps exactly that — no `dqcoeff`, no `ta`/`tl`, no 256-byte
    /// inline pair on a 4x4, nothing at all for an eob-0 txb, and one heap
    /// slab per leaf instead of one `Vec` per plane. MEASURED 2026-09-24 at
    /// 1024x1024 `--cpu-used 0` on noise content (85k leaves, mostly 4x4):
    /// the `LeafEncodeOut` form held ~140 MB at peak (KB-69); see the KB for
    /// the compact number. `Box`ed so `LeafWinner` — cloned per partition
    /// candidate — carries a pointer, not a ~300-byte inline `Option`.
    pub replay: Option<Box<RetainedLeaf>>,
}

impl LeafWinner {
    /// A never-coded placeholder for a rectangular partition's second
    /// sub-block whose origin is off-frame at a partial edge superblock — the
    /// C's `is_not_edge_block[i]`-false case where `rd_pick_rect_partition`
    /// searches only sub-0 (partition_search.c:3604). Every tree walker guards
    /// the sub-1 frame bound (`if mi_row/col + hbs < mi_rows/cols`) before
    /// touching it, so this is inert; `bsize` carries the nominal rect subsize
    /// only to satisfy the in-guard `debug_assert_eq!(s1.bsize, subsize)` in
    /// the (unreached) coded branch.
    pub fn off_frame_placeholder(bsize: usize) -> Self {
        LeafWinner {
            bsize,
            mode: 0,
            angle_delta_y: 0,
            use_filter_intra: false,
            filter_intra_mode: 0,
            tx_size: 0,
            luma_edge_filter_type: 0,
            uv_mode: 0,
            angle_delta_uv: 0,
            cfl_alpha_idx: 0,
            cfl_alpha_signs: 0,
            uv_edge_filter_type: 0,
            tx_type_map: Vec::new(),
            palette_y: None,
            palette_uv: None,
            skip_txfm: false,
            skip_mode_second_mv: None,
            skippable: false,
            use_intrabc: false,
            inter_tx_size: [0; 16],
            dv_row: 0,
            dv_col: 0,
            dv_ref_row: 0,
            dv_ref_col: 0,
            is_inter: false,
            ref_frame0: 0,
            ref_frame1: -1,
            inter_mode: 0,
            mv_row: 0,
            mv_col: 0,
            inter_mode_context: 0,
            motion: None,
            interp_filter: 0,
            motion_mode: Default::default(),
            sub8x8_chroma_motion: None,
            raw_rdstats: PartRdStats::invalid(),
            replay: None,
        }
    }

    /// The block's per-mi DV projection for the search-side [`ModeGrid`] DV
    /// grid (the `find_dv_ref_mvs` neighbour source + skip context). Intra
    /// winners project `use_intrabc = false`, dv = 0.
    pub fn dv_cell(&self) -> crate::intrabc_search::DvCell {
        crate::intrabc_search::DvCell {
            bsize: self.bsize as u8,
            // An INTER leaf projects its inter mode (NEARESTMV..NEWMV) — the
            // ref-MV scan's `add_ref_mv_candidate` matches on it. Otherwise
            // DC_PRED for an intrabc block (dead), else the intra mode.
            mode: if self.is_inter {
                self.inter_mode as u8
            } else if self.use_intrabc {
                0
            } else {
                self.mode as u8
            },
            use_intrabc: self.use_intrabc,
            skip_txfm: self.skip_txfm,
            skip_mode: self.skip_mode_second_mv.is_some(),
            second_mv: self.second_mv().map(|(r, c)| (r as i16, c as i16)),
            // The 1/8-pel motion vector for an inter leaf, the DV for intrabc.
            dv_row: if self.is_inter {
                self.mv_row as i16
            } else {
                self.dv_row as i16
            },
            dv_col: if self.is_inter {
                self.mv_col as i16
            } else {
                self.dv_col as i16
            },
            ref_frame0: if self.is_inter { self.ref_frame0 } else { 0 },
            ref_frame1: self.ref_frame1,
            interp_filter: if self.is_inter { self.interp_filter } else { 0 },
        }
    }

    pub(crate) fn second_mv(&self) -> Option<(i32, i32)> {
        self.skip_mode_second_mv
            .or(self.motion_mode.compound.map(|motion| motion.second_mv))
    }
}

/// The frame/tile environment shared by every leaf of one dry-run walk.
pub struct SbEncodeEnv<'a> {
    pub sb_size: usize,
    pub mi_rows: i32,
    pub mi_cols: i32,
    /// `cm->width` — the frame's TRUE CROP width in luma pixels.
    ///
    /// **Not** `mi_cols * 4` (KB-28). `av1_get_MBs` (alloccommon.c:30-33) sets
    /// `mi_cols = ALIGN_POWER_OF_TWO(width, 3) >> MI_SIZE_LOG2`, so the
    /// mi-aligned extent runs up to **7 px larger** than the crop on each
    /// axis. Every framesize predicate libaom evaluates keys on `cm->width` /
    /// `cm->height` and never on the mi extent:
    /// * `AOMMIN(cm->width, cm->height) >= 480 / >= 720`
    ///   (`set_allintra_speed_feature_framesize_dependent`,
    ///   speed_features.c:169-170; `intra_mode_cnn_partition`'s res tier,
    ///   partition_strategy.c:311-312; `av1_ml_prune_4_partition`'s `res_idx`,
    ///   partition_strategy.c:1349-1352);
    /// * `cm->width * cm->height` vs `RESOLUTION_720P`
    ///   (`set_vbp_thresholds`, var_based_part.c:667 -> `..._key_frame` :547).
    ///
    /// Re-deriving any of those from `mi_cols`/`mi_rows` inside the walk is
    /// playbook §13's failure mode with a different spelling — the resolved
    /// frame-level fact must be carried down, not reconstructed.
    pub frame_width: i32,
    /// `cm->height` — see [`frame_width`](Self::frame_width).
    pub frame_height: i32,
    /// Tile bounds (mi units; interior fixtures use 0 / large ends).
    pub tile_row_start: i32,
    pub tile_col_start: i32,
    pub tile_row_end: i32,
    pub tile_col_end: i32,
    pub monochrome: bool,
    pub ss_x: usize,
    pub ss_y: usize,
    pub bd: u8,
    pub lossless: bool,
    pub reduced_tx_set_used: bool,
    pub disable_edge_filter: bool,
    pub filter_type: i32,
    /// One stride shared by all planes (fixture convenience — the walk only
    /// ever derives per-plane offsets from it).
    pub stride: usize,
    /// Source planes + the BAND BASE of each: every pixel offset derived in
    /// the walk is `mi_row*4*stride + mi_col*4 - base_*`, i.e. `base_*` is the
    /// absolute index of the slice's element 0 — 0 when the slices span the
    /// whole plane (the serial path), the row-tile band's start when
    /// `key_frame` hands a row-parallel worker its own sub-slice of the
    /// shared planes. Subtracted (not added) so a worker's band can sit at a
    /// nonzero plane offset while the walk keeps using absolute mi coords.
    pub src_y: &'a [u16],
    pub src_u: &'a [u16],
    pub src_v: &'a [u16],
    /// The FULL-frame luma source, indexed absolutely — for the one walk
    /// reader that is not tile-band-bounded: `extract_intra_cnn_window`'s
    /// 65x65 crop-clamped window reads a row above the SB (and past the tile's
    /// bottom edge), matching C's read of the border-extended `x->src.buf`.
    /// Equals `src_y` when the walk holds the whole plane.
    pub src_y_frame: &'a [u16],
    pub base_y: usize,
    pub base_uv: usize,
    // Quantizer rows per plane.
    pub rows_y: &'a aom_dsp::quant::PlaneQuantRows<'a>,
    pub rows_u: &'a aom_dsp::quant::PlaneQuantRows<'a>,
    pub rows_v: &'a aom_dsp::quant::PlaneQuantRows<'a>,
    /// `x->rdmult` as `setup_block_rdmult` leaves it — frame-constant at
    /// GOOD/KEY/NO_AQ; the per-SB ALLINTRA modifier fold is the SB-level
    /// caller's (constant across one SB's recursion either way). Under a
    /// perceptual tune ([`ssim`](Self::ssim)) it is only the SB-ROOT value —
    /// every deeper node re-derives it via [`Self::node_env`].
    pub rdmult: i32,
    /// `cpi->ssim_rdmult_scaling_factors` + the per-node fold inputs
    /// (KB-59): `Some` iff `oxcf.tune_cfg.tuning` is SSIM/IQ/SSIMULACRA2
    /// (encoder.c:4301-4305), making `x->rdmult` position- and
    /// size-dependent through `setup_block_rdmult`'s `av1_set_ssim_rdmult`
    /// arm (partition_search.c:628-631).
    pub ssim: Option<SsimRdmult<'a>>,
    pub sharpness: i32,
    pub enable_optimize_b: TrellisOptType,
    /// sf `tx_sf.use_chroma_trellis_rd_mult` (ALLINTRA 1 / GOOD 0).
    pub use_chroma_trellis_rd_mult: bool,
    /// Coefficient cost tables: the full REAL per-(txs_ctx, eob_multi_size)
    /// luma (PLANE_TYPE_Y) and chroma (PLANE_TYPE_UV) sets — the trellis rate
    /// inputs. Callers select the per-tx_size view via `CoeffCostSet::tables`
    /// at each construction site that knows the txb's actual tx_size.
    pub coeff_costs_y: &'a CoeffCostSet,
    pub coeff_costs_uv: &'a CoeffCostSet,
    /// `txfm_partition_cost` for the per-SB (INTERNAL_COST_UPD_SB) refresh —
    /// the var-tx split-flag costs from the LIVE txfm_partition CDF. Read only
    /// by the intrabc COEFF-arm var-tx (`IntrabcLeafArgs.txfm_partition_costs`);
    /// zeroed on the intra envelope where the var-tx never runs (byte-inert).
    pub txfm_partition_costs: [[i32; 2]; 21],
    /// UV tx-type cost tables — REQUIRED by [`UvRdEnv`] but never read by
    /// the encode arm (chroma codes no tx-type bits); zeroed tables are
    /// fine.
    pub tx_type_costs: &'a aom_dsp::txb::TxTypeCosts,
    /// Frame QM levels (`qmatrix_level_{y,u,v}`), `None` = QM off — threaded
    /// into every leaf re-encode (search context-prop AND pack output).
    pub qm_levels: Option<[usize; 3]>,
    /// `oxcf.tune_cfg` knobs ([`crate::TuneKnobs`]): QM-PSNR trellis/search
    /// distortion metric + the IQ/SSIMULACRA2 trellis rshift. `Default` =
    /// the PSNR envelope (byte-identical to the pre-tune path).
    pub tune: crate::TuneKnobs,
    /// `--deltaq-mode=6` (DELTA_Q_VARIANCE_BOOST) frame context — `Some`
    /// makes [`crate::pack::pack_tile`] derive a per-superblock qindex from
    /// source variance (`setup_delta_q`, encodeframe.c:341) and re-select
    /// quantizer rows + rdmult per SB. `None` (default) = the proven
    /// fixed-qindex envelope, byte-identical.
    pub deltaq: Option<DeltaQFrameCtx<'a>>,
    /// The stored reference frame for a P/B-frame encode (INTER-ENCODE chunk
    /// 2): frame 0's filtered, decoded recon. `Some` whenever
    /// `PickFrameCfg::inter` is `Some` (the inter leaf search predicts from
    /// it, and [`encode_b_intra_dry`]'s inter arm reconstructs from it).
    /// `None` on every KEY/intra envelope — byte-inert by construction.
    pub ref_frame: Option<&'a crate::inter_frame::PredictionReferences<'a>>,
    /// Extend partially visible GOOD inter transforms using their residuals.
    pub do_border_pad: bool,
    /// Cooperative cancellation + progress pulse, polled at partition-node and
    /// leaf granularity inside the RD walk ([`crate::pack::pack_tile_lr_stop`]'s
    /// per-superblock cadence alone leaves a ~850 ms blind spot at
    /// `cpu_used=0`). `None` (every non-stop caller) is byte-inert by
    /// construction.
    pub stop: Option<&'a dyn how_far::Pulse>,
}

impl SbEncodeEnv<'_> {
    /// Band-relative luma offset of the block at absolute mi (`mi_row`,
    /// `mi_col`): `(mi_row*4)*stride + mi_col*4 - base_y`. The one place the
    /// src/recon band convention lives — see [`SbEncodeEnv::src_y`].
    #[inline]
    pub fn y_off(&self, mi_row: i32, mi_col: i32) -> usize {
        (mi_row as usize * 4) * self.stride + mi_col as usize * 4 - self.base_y
    }

    /// Band-relative chroma offset — [`crate::intra_uv_rd::chroma_plane_offset`]
    /// on this env's `base_uv`/`stride`/`ss_x`/`ss_y`.
    #[inline]
    pub fn uv_off(&self, mi_row: i32, mi_col: i32, bsize: usize) -> usize {
        crate::intra_uv_rd::chroma_plane_offset(
            self.base_uv,
            self.stride,
            mi_row,
            mi_col,
            bsize,
            self.ss_x,
            self.ss_y,
        )
    }

    /// Visible plane pixels from this block's origin when border padding is enabled.
    pub(crate) fn pixels_to_frame_edge(
        &self,
        mi_row: i32,
        mi_col: i32,
        chroma: bool,
    ) -> Option<(usize, usize)> {
        self.do_border_pad.then(|| {
            let (sx, sy) = if chroma {
                (self.ss_x, self.ss_y)
            } else {
                (0, 0)
            };
            let w = (self.frame_width as usize).div_ceil(1 << sx);
            let h = (self.frame_height as usize).div_ceil(1 << sy);
            let x = (mi_col as usize >> sx) * 4;
            let y = (mi_row as usize >> sy) * 4;
            (w.saturating_sub(x), h.saturating_sub(y))
        })
    }

    pub(crate) fn frame_edge_for_block(
        &self,
        bsize: usize,
        mi_row: i32,
        mi_col: i32,
    ) -> Option<crate::border_pad::FrameEdge> {
        let bottom = self.frame_height - (mi_row * 4 + crate::tx_search::BLK_H_B[bsize] as i32);
        let right = self.frame_width - (mi_col * 4 + crate::tx_search::BLK_W_B[bsize] as i32);
        (self.do_border_pad && (bottom < 0 || right < 0))
            .then_some(crate::border_pad::FrameEdge { bottom, right })
    }

    /// `AOMMIN(cm->width, cm->height)`, based on the true frame crop.
    #[inline]
    pub fn frame_min_dim(&self) -> i32 {
        self.frame_width.min(self.frame_height)
    }

    /// `setup_block_rdmult`'s full per-node `x->rdmult` under a perceptual
    /// tune (partition_search.c:596-659): `av1_set_ssim_rdmult`'s
    /// geometric-mean fold at `(mi_row, mi_col, bsize)` over the pre-ssim
    /// input, then the ALLINTRA `x->intra_sb_rdmult_modifier` tail. Without
    /// a tune or objective delta-q, `x->rdmult` is constant within an SB.
    pub fn node_rdmult(&self, bsize: usize, mi_row: i32, mi_col: i32) -> i32 {
        let Some(sc) = &self.ssim else {
            if let Some(dq) = self.deltaq {
                return dq.node_rdmult(bsize, mi_row, mi_col, self.rdmult);
            }
            return self.rdmult;
        };
        let folded = crate::allintra_vis::ssim_fold_rdmult(
            sc.factors,
            sc.cols,
            self.mi_cols,
            self.mi_rows,
            bsize,
            mi_row,
            mi_col,
            sc.pre_rdmult,
        );
        // `x->rdmult = (x->rdmult * x->intra_sb_rdmult_modifier) >> 7`,
        // floored at 1 (:652-657).
        let rdm = crate::partition_pick::fold_intra_sb_rdmult(folded, sc.intra_modifier);
        if aom_dsp::trace_on!(aom_dsp::trace::Trace::Ssm) {
            aom_dsp::trace_out!("[ssm-port] node({mi_row},{mi_col}) bsize={bsize} rdm={rdm}");
        }
        rdm
    }

    /// The `x->rdmult` view a C node scope sees after its own
    /// `setup_block_rdmult`: `self` with `rdmult` re-folded at
    /// `(bsize, mi_row, mi_col)`. Cheap — every field is a reference or
    /// scalar. Identity when [`ssim`](Self::ssim) is `None`.
    pub fn node_env(&self, bsize: usize, mi_row: i32, mi_col: i32) -> Self {
        SbEncodeEnv {
            rdmult: self.node_rdmult(bsize, mi_row, mi_col),
            ..*self
        }
    }

    /// `cm->width * cm->height` — `set_vbp_thresholds`' `num_pixels`
    /// (var_based_part.c:667). `i64` because the product overflows `i32` above
    /// ~46k x 46k and the C compare is against `RESOLUTION_*` int constants.
    #[inline]
    pub fn frame_num_pixels(&self) -> i64 {
        i64::from(self.frame_width) * i64::from(self.frame_height)
    }

    /// Assert the crop dims are consistent with the mi grid built from them:
    /// `mi_cols * 4 == ALIGN_POWER_OF_TWO(cm->width, 3)` (alloccommon.c:30-33).
    ///
    /// This is the structural half of the KB-28 fix. It cannot detect a caller
    /// that passed a *plausible but wrong* crop, but it does catch the exact
    /// defect KB-28 was: handing the walk the mi-ALIGNED extent as if it were
    /// the crop is only consistent when the two genuinely coincide, and the
    /// upper bound below fails the moment a caller passes something larger.
    ///
    /// Fixtures whose `mi_*` are not even (so `mi_* * 4` is not a multiple of
    /// 8, unreachable for a real frame) are accepted by the range form.
    #[inline]
    pub fn assert_crop_dims_match_mi(&self, who: &str) {
        for (label, crop, mi) in [
            ("width", self.frame_width, self.mi_cols * 4),
            ("height", self.frame_height, self.mi_rows * 4),
        ] {
            assert!(
                crop <= mi && crop > mi - 8,
                "{who}: SbEncodeEnv::frame_{label} is {crop} on a frame whose \
                 mi grid spans {mi} px. `av1_get_MBs` (alloccommon.c:30-33) \
                 aligns the mi grid UP to 8 px, so the crop must lie in \
                 ({}, {mi}]. Passing the mi-aligned extent as the crop is the \
                 KB-28 defect — every framesize predicate then reads up to 7 px \
                 too large.",
                mi - 8
            );
        }
    }
}

/// The frame-level inputs of the per-SB Variance Boost delta-q derivation
/// (`cm->delta_q_info` + the quantizer tables `av1_init_plane_quantizers`
/// re-selects rows from at each SB's adjusted qindex).
#[derive(Clone, Copy)]
pub struct DeltaQFrameCtx<'a> {
    /// The frame quantizer tables ([`aom_dsp::quant::av1_build_quantizer`] output)
    /// — per-SB rows are re-selected from these at the adjusted qindex.
    pub quants: &'a aom_dsp::quant::Quants,
    pub deq: &'a aom_dsp::quant::Dequants,
    /// `quant_params->base_qindex`.
    pub base_qindex: i32,
    /// `delta_q_info.delta_q_res` ([`crate::allintra_vis::variance_boost_delta_q_res`]
    /// for mode 6; [`crate::allintra_vis::DELTA_Q_RES_PERCEPTUAL`] = 4 for mode 3).
    pub delta_q_res: i32,
    /// `--deltaq-strength` percent (default 100) — Variance-Boost (mode 6) only.
    pub deltaq_strength: u32,
    /// `Some` selects `--deltaq-mode=3` (`DELTA_Q_PERCEPTUAL_AI`): the per-SB
    /// qindex comes from this precomputed wiener-variance map
    /// ([`crate::allintra_vis::av1_get_sbq_perceptual_ai`]) instead of the
    /// source-variance boost. `None` = `--deltaq-mode=6` (Variance Boost, the
    /// [`deltaq_strength`](Self::deltaq_strength) path) unless
    /// [`perceptual_wavelet`](Self::perceptual_wavelet) selects mode 2.
    pub perceptual_ai: Option<&'a crate::allintra_vis::WeberVarMap>,
    /// `Some(is_screen_content)` selects `--deltaq-mode=2`
    /// (`DELTA_Q_PERCEPTUAL`, wavelet AC energy): the per-SB qindex comes from
    /// the SB source wavelet energy ([`crate::allintra_vis::setup_delta_q_perceptual`]).
    /// The bool is `cpi->is_screen_content_type` (the rate-model enumerator).
    /// Mutually exclusive with [`perceptual_ai`](Self::perceptual_ai) (mode 3);
    /// when both are `None` the ctx is `--deltaq-mode=6` (Variance Boost).
    pub perceptual_wavelet: Option<bool>,
    /// TPL dependency model for objective delta-q in GOOD video.
    pub objective: Option<&'a crate::tpl_model::TplDeltaQFrame<'a>>,
    /// Regularized SB dependency ratio and base RD multiplier for node search.
    pub objective_sb_rdmult: Option<(f64, i32)>,
    /// `mi_size_wide[sb_size]` — the SB mi extent the mode-3 per-SB wiener
    /// window uses (unused when `perceptual_ai` is `None`).
    pub sb_mi: i32,
    /// `--delta-lf-mode=1` (`enable_deltalf_mode`, gated on `deltaq_mode !=
    /// NO_DELTA_Q`): when true the per-SB `delta_lf_from_base` is derived from
    /// each SB's `delta_qindex` (`setup_delta_q`, encodeframe.c:377-399) and
    /// coded alongside the delta-qindex. `delta_lf_res = DEFAULT_DELTA_LF_RES`
    /// (2), `delta_lf_multi = DEFAULT_DELTA_LF_MULTI` (0/single).
    pub delta_lf_present: bool,
    /// `rt_sf.use_nonrd_pick_mode` (allintra speed >= 8): C routes every mode
    /// through `setup_delta_q_nonrd` (encodeframe.c:246) instead, where the
    /// deferred token emit means `xd->current_base_qindex` never advances
    /// between SBs — every SB's adjust runs against the FRAME base, not the
    /// previous SB's qindex (KB-58: measured `run=80` for all four SBs of the
    /// s8 cell while the signalled stream deltas advance normally at emit).
    /// Modes 2/3 degenerate to identity there (the nonrd arm only computes
    /// VARIANCE_BOOST); the flag is harmless under them since the pre-pass
    /// already collapses the frame to `delta_q_present = false`.
    pub nonrd: bool,
    /// Optional per-superblock target qindex grid (`n_sb_y * n_sb_x`, raster
    /// order) plus `n_sb_x` stride supplied by perceptual RDO. Strictly `None`
    /// on all default/C-parity paths (byte-identical).
    pub custom_sb_qindex: Option<(&'a [i32], i32)>,
}

/// The `av1_set_ssim_rdmult` inputs for one superblock's subtree
/// (encodeframe_utils.c:25-89): the frame's per-16x16 scaling grid plus the
/// two `x->rdmult` inputs `setup_block_rdmult` computes before/after the
/// fold. `pre_rdmult` is the value entering the ssim arm — the frame
/// `RDMULT`, or `av1_get_cb_rdmult`'s per-SB delta-q result on the RD path
/// (partition_search.c:621-624); `intra_modifier` is
/// `x->intra_sb_rdmult_modifier`, folded after (:652-655).
#[derive(Clone, Copy)]
pub struct SsimRdmult<'a> {
    /// `cpi->ssim_rdmult_scaling_factors` — the `cols`-wide 16x16 grid from
    /// [`crate::allintra_vis::ssim_rdmult_scaling_factors`].
    pub factors: &'a [f64],
    pub cols: i32,
    /// `x->rdmult` at the ssim arm's entry (per-SB when delta-q is live).
    pub pre_rdmult: i32,
    /// `x->intra_sb_rdmult_modifier` (per-SB reset 128 on the VBP/nonrd
    /// arms; the variance-derived modifier on `av1_rd_pick_partition`).
    pub intra_modifier: i32,
}

impl DeltaQFrameCtx<'_> {
    /// `setup_delta_q`'s per-SB qindex dispatch (encodeframe.c:330-356) for the
    /// SB at (`mi_row`, `mi_col`): PERCEPTUAL_AI reads the wiener-variance map,
    /// PERCEPTUAL the SB source wavelet AC energy, VARIANCE_BOOST the source
    /// variance; each then deadzone-quantizes against `running` (the tile's
    /// running `current_base_qindex`) via `av1_adjust_q_from_delta_q_res`.
    /// Shared by every emit pass (the search pack AND the CDEF/LR repack) so
    /// all of them derive the same per-SB qindex sequence. `sb_off` is the
    /// SB's pixel offset into `src_y` (`mi_row*4*stride + mi_col*4` + the
    /// tile's `base_y`).
    #[allow(clippy::too_many_arguments)]
    pub fn sb_qindex(
        &self,
        src_y: &[u16],
        sb_off: usize,
        stride: usize,
        bd: u8,
        mi_row: i32,
        mi_col: i32,
        running: i32,
    ) -> i32 {
        // `setup_delta_q_nonrd` (encodeframe.c:246-278): the deferred emit keeps
        // `xd->current_base_qindex` at the frame base for the whole tile, and
        // only VARIANCE_BOOST computes a qindex — modes 2/3 take the base.
        if self.nonrd {
            let raw = if self.perceptual_ai.is_none() && self.perceptual_wavelet.is_none() {
                crate::allintra_vis::variance_boost_raw_qindex(
                    src_y,
                    sb_off,
                    stride,
                    bd,
                    self.base_qindex,
                    self.deltaq_strength,
                )
            } else {
                self.base_qindex
            };
            return crate::allintra_vis::av1_adjust_q_from_delta_q_res(
                self.delta_q_res,
                self.base_qindex,
                raw,
            );
        }
        if let Some((grid, n_sb_x)) = self.custom_sb_qindex {
            let sb_r = mi_row / self.sb_mi;
            let sb_c = mi_col / self.sb_mi;
            let idx = (sb_r * n_sb_x + sb_c) as usize;
            let raw = grid.get(idx).copied().unwrap_or(self.base_qindex);
            return crate::allintra_vis::av1_adjust_q_from_delta_q_res(
                self.delta_q_res,
                running,
                raw,
            );
        }
        if let Some(model) = self.objective {
            model.sb_qindex(mi_row, mi_col, running)
        } else if let Some(map) = self.perceptual_ai {
            crate::allintra_vis::setup_delta_q_perceptual_ai(
                map,
                self.base_qindex,
                bd,
                self.delta_q_res,
                self.sb_mi,
                mi_row,
                mi_col,
                running,
            )
        } else if let Some(is_screen) = self.perceptual_wavelet {
            let sb_px = self.sb_mi as usize * 4;
            crate::allintra_vis::setup_delta_q_perceptual(
                src_y,
                sb_off,
                stride,
                bd,
                self.base_qindex,
                is_screen,
                sb_px,
                sb_px,
                (sb_px * sb_px).trailing_zeros(),
                self.delta_q_res,
                running,
            )
        } else {
            crate::allintra_vis::setup_delta_q_variance_boost(
                src_y,
                sb_off,
                stride,
                bd,
                self.base_qindex,
                self.deltaq_strength,
                self.delta_q_res,
                running,
            )
        }
    }

    pub(crate) fn with_sb_rdmult(mut self, row: i32, col: i32, rdmult: i32) -> Self {
        self.objective_sb_rdmult = self
            .objective
            .map(|model| (model.sb_rd_weight(row, col), rdmult));
        self
    }

    pub(crate) fn node_rdmult(&self, bsize: usize, row: i32, col: i32, fallback: i32) -> i32 {
        let (Some(model), Some((weight, sb_rdmult))) = (self.objective, self.objective_sb_rdmult)
        else {
            return fallback;
        };
        model.block_rdmult(
            row,
            col,
            MI_SIZE_HIGH_B[bsize] as i32,
            MI_SIZE_WIDE_B[bsize] as i32,
            weight,
            sb_rdmult,
        )
    }
}

/// One leaf's re-encode outputs (differential visibility).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafEncodeOut {
    pub mi_row: i32,
    pub mi_col: i32,
    pub bsize: usize,
    pub is_chroma_ref: bool,
    pub store_y: bool,
    pub y: EncodeIntraPlaneOutcome,
    pub u: Option<EncodeIntraPlaneOutcome>,
    pub v: Option<EncodeIntraPlaneOutcome>,
}

/// One retained txb: what `pack_leaf` and `stamp_leaf_ctx` read of a
/// [`crate::encode_intra::TxbEncode`], and nothing else. 12 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetainedTxb {
    pub tx_type: u8,
    pub txb_entropy_ctx: u8,
    pub txb_skip_ctx: u8,
    pub dc_sign_ctx: u8,
    pub eob: u16,
    /// Coefficient area (`txb_wide * txb_high`); `0` on the skip arm.
    pub n: u16,
    /// Offset of this txb's raster `qcoeff[..n]` in [`RetainedLeaf::q`];
    /// meaningful only when `eob > 0` (an eob-0 txb keeps no coefficients:
    /// `write_coeffs_txb_full` and `txb_entropy_context` both return before
    /// reading any).
    pub q_off: u32,
}

/// The compact form of a [`LeafEncodeOut`] kept on [`LeafWinner::replay`]
/// for the frame (KB-69). Round-trips through [`RetainedLeaf::inflate_into`]
/// to everything the pack consumes; `dqcoeff` and the `ta`/`tl` context
/// tails come back zeroed because no pack-side reader touches them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetainedLeaf {
    pub mi_row: i32,
    pub mi_col: i32,
    pub bsize: u8,
    pub is_chroma_ref: bool,
    pub store_y: bool,
    has_uv: bool,
    ny: u16,
    nu: u16,
    nv: u16,
    /// `y ‖ u ‖ v` txb headers.
    txbs: Box<[RetainedTxb]>,
    /// Concatenated raster `qcoeff` of every eob > 0 txb — `i16` whenever
    /// every level fits (always at bd8; usually at bd10), `i32` otherwise.
    q: RetainedSlab,
}

/// The coefficient slab of a [`RetainedLeaf`], narrowed when it can be.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RetainedSlab {
    I16(Box<[i16]>),
    I32(Box<[i32]>),
}

impl RetainedSlab {
    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            RetainedSlab::I16(v) => v.len(),
            RetainedSlab::I32(v) => v.len(),
        }
    }
    fn bytes(&self) -> usize {
        match self {
            RetainedSlab::I16(v) => v.len() * 2,
            RetainedSlab::I32(v) => v.len() * 4,
        }
    }
    /// Widen `[off..off + n]` into `dst`.
    fn read_into(&self, off: usize, n: usize, dst: &mut [i32]) {
        match self {
            RetainedSlab::I16(v) => {
                for (d, &x) in dst[..n].iter_mut().zip(&v[off..off + n]) {
                    *d = x as i32;
                }
            }
            RetainedSlab::I32(v) => dst[..n].copy_from_slice(&v[off..off + n]),
        }
    }
}

impl RetainedLeaf {
    /// Compact `out`. Two heap allocations (headers + coefficient slab).
    pub fn compact(out: &LeafEncodeOut) -> Box<Self> {
        let planes = [Some(&out.y), out.u.as_ref(), out.v.as_ref()];
        let n_txbs: usize = planes.iter().flatten().map(|p| p.txbs.len()).sum();
        let n_q: usize = planes
            .iter()
            .flatten()
            .flat_map(|p| p.txbs.iter())
            .filter(|t| t.eob > 0)
            .map(|t| t.qcoeff().len())
            .sum();
        let narrow = planes
            .iter()
            .flatten()
            .flat_map(|p| p.txbs.iter())
            .filter(|t| t.eob > 0)
            .flat_map(|t| t.qcoeff().iter())
            .all(|&v| i16::try_from(v).is_ok());
        let mut txbs = Vec::with_capacity(n_txbs);
        let mut q16: Vec<i16> = Vec::with_capacity(if narrow { n_q } else { 0 });
        let mut q32: Vec<i32> = Vec::with_capacity(if narrow { 0 } else { n_q });
        let mut counts = [0u16; 3];
        for (pi, plane) in planes.iter().enumerate() {
            let Some(plane) = plane else { continue };
            counts[pi] = plane.txbs.len() as u16;
            for t in plane.txbs.iter() {
                let qc = t.qcoeff();
                let q_off = (if narrow { q16.len() } else { q32.len() }) as u32;
                if t.eob > 0 {
                    if narrow {
                        q16.extend(qc.iter().map(|&v| v as i16));
                    } else {
                        q32.extend_from_slice(qc);
                    }
                }
                txbs.push(RetainedTxb {
                    tx_type: t.tx_type as u8,
                    txb_entropy_ctx: t.txb_entropy_ctx,
                    txb_skip_ctx: t.txb_skip_ctx as u8,
                    dc_sign_ctx: t.dc_sign_ctx as u8,
                    eob: t.eob,
                    n: qc.len() as u16,
                    q_off,
                });
            }
        }
        Box::new(RetainedLeaf {
            mi_row: out.mi_row,
            mi_col: out.mi_col,
            bsize: out.bsize as u8,
            is_chroma_ref: out.is_chroma_ref,
            store_y: out.store_y,
            has_uv: out.u.is_some(),
            ny: counts[0],
            nu: counts[1],
            nv: counts[2],
            txbs: txbs.into_boxed_slice(),
            q: if narrow {
                RetainedSlab::I16(q16.into_boxed_slice())
            } else {
                RetainedSlab::I32(q32.into_boxed_slice())
            },
        })
    }

    /// Rebuild the pack's working form into `out`, reusing its `TxbsVec`
    /// allocations (they return to the pool on clear/drop anyway).
    pub fn inflate_into(&self, out: &mut LeafEncodeOut) {
        use crate::encode_intra::{EncodeIntraPlaneOutcome, TxbEncode, TxbsVec, coeff_pair};
        static ZEROS: [i32; 1024] = [0; 1024];
        out.mi_row = self.mi_row;
        out.mi_col = self.mi_col;
        out.bsize = self.bsize as usize;
        out.is_chroma_ref = self.is_chroma_ref;
        out.store_y = self.store_y;
        let mut wide = [0i32; 1024];
        let mut fill =
            |plane: &mut EncodeIntraPlaneOutcome, hdrs: &[RetainedTxb], q: &RetainedSlab| {
                plane.txbs.clear();
                plane.txbs.reserve(hdrs.len());
                for h in hdrs {
                    let n = h.n as usize;
                    let coeffs = if h.eob > 0 {
                        q.read_into(h.q_off as usize, n, &mut wide);
                        coeff_pair(&wide[..n], &ZEROS[..n])
                    } else {
                        Default::default()
                    };
                    plane.txbs.push(TxbEncode {
                        tx_type: h.tx_type as usize,
                        eob: h.eob,
                        txb_entropy_ctx: h.txb_entropy_ctx,
                        coeffs,
                        txb_skip_ctx: h.txb_skip_ctx as usize,
                        dc_sign_ctx: h.dc_sign_ctx as usize,
                    });
                }
                plane.ta = [0; 32];
                plane.tl = [0; 32];
            };
        let (ny, nu, nv) = (self.ny as usize, self.nu as usize, self.nv as usize);
        fill(&mut out.y, &self.txbs[..ny], &self.q);
        if self.has_uv {
            let u = out.u.get_or_insert_with(|| EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0; 32],
                tl: [0; 32],
            });
            fill(u, &self.txbs[ny..ny + nu], &self.q);
            let v = out.v.get_or_insert_with(|| EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0; 32],
                tl: [0; 32],
            });
            fill(v, &self.txbs[ny + nu..ny + nu + nv], &self.q);
        } else {
            out.u = None;
            out.v = None;
        }
    }

    /// A fresh working form (three pooled `TxbsVec`s).
    pub fn inflate(&self) -> LeafEncodeOut {
        let mut out = LeafEncodeOut {
            mi_row: 0,
            mi_col: 0,
            bsize: 0,
            is_chroma_ref: false,
            store_y: false,
            y: crate::encode_intra::EncodeIntraPlaneOutcome {
                txbs: crate::encode_intra::TxbsVec::new(),
                ta: [0; 32],
                tl: [0; 32],
            },
            u: None,
            v: None,
        };
        self.inflate_into(&mut out);
        out
    }

    /// Heap bytes this retained leaf owns (for the memory census).
    pub fn heap_bytes(&self) -> usize {
        self.txbs.len() * core::mem::size_of::<RetainedTxb>() + self.q.bytes()
    }

    /// `true` when the coefficient slab is stored narrow (`i16`).
    pub fn is_narrow(&self) -> bool {
        matches!(self.q, RetainedSlab::I16(_))
    }
}

/// A picked partition tree (`pc_tree` slice): NONE leaves + SPLIT nodes +
/// HORZ/VERT rect pairs.
#[derive(Clone, Debug)]
pub enum SbTree {
    /// PARTITION_NONE at this node — the leaf winner.
    Leaf(LeafWinner),
    /// PARTITION_SPLIT — 4 children in raster order.
    Split(Box<[SbTree; 4]>),
    /// PARTITION_HORZ — `pc_tree->horizontal[2]`: the top sub-block at the
    /// node origin + the bottom at `mi_row + hbs` (both winners' bsize is
    /// the HORZ subsize). Interior envelope: both present (an edge HORZ
    /// with only sub-0 coded — `!has_rows` — is out of envelope).
    Horz(Box<[LeafWinner; 2]>),
    /// PARTITION_VERT — `pc_tree->vertical[2]`: left + right sub-blocks.
    Vert(Box<[LeafWinner; 2]>),
    /// PARTITION_HORZ_4 — `pc_tree->horizontal4[4]`: 4 equal-height
    /// horizontal strips in top-to-bottom order (module docs on
    /// [`crate::partition_pick::rd_pick_partition_real`]'s 4-way stage).
    /// Interior envelope: all 4 present (a frame-edge HORZ_4 with fewer
    /// than 4 coded strips is out of envelope, matching the existing
    /// Horz/Vert interior-only scope).
    Horz4(Box<[Option<LeafWinner>; 4]>),
    /// PARTITION_VERT_4 — `pc_tree->vertical4[4]`: 4 equal-width vertical
    /// strips in left-to-right order.
    Vert4(Box<[Option<LeafWinner>; 4]>),
    /// PARTITION_HORZ_A — `pc_tree->horizontala[3]`: top-left quarter,
    /// top-right quarter (both `bsize2` = SPLIT subsize), then the full-width
    /// bottom half (`subsize` = HORZ subsize) — `ab_subsize[HORZ_A]`/
    /// `ab_mi_pos[HORZ_A]`, partition_search.c:3805-3821. Interior envelope
    /// only (matches `allow_ab_partition_search`'s own `has_rows && has_cols`
    /// requirement — module docs on `rd_pick_partition_real`'s AB stage): all
    /// 3 sub-blocks always present, no frame-bound gating (the C's own
    /// `encode_sb` AB arms carry none either, partition_search.c:1652-1673).
    HorzA(Box<[LeafWinner; 3]>),
    /// PARTITION_HORZ_B — `pc_tree->horizontalb[3]`: full-width top half
    /// (`subsize`), then bottom-left quarter, bottom-right quarter (both
    /// `bsize2`) — `ab_subsize[HORZ_B]`, partition_search.c:3808-3813.
    HorzB(Box<[LeafWinner; 3]>),
    /// PARTITION_VERT_A — `pc_tree->verticala[3]`: top-left quarter,
    /// bottom-left quarter (both `bsize2`), then the full-height right half
    /// (`subsize` = VERT subsize) — `ab_subsize[VERT_A]`,
    /// partition_search.c:3810-3814 (column-axis mirror of HORZ_A).
    VertA(Box<[LeafWinner; 3]>),
    /// PARTITION_VERT_B — `pc_tree->verticalb[3]`: full-height left half
    /// (`subsize`), then top-right quarter, bottom-right quarter (both
    /// `bsize2`) — `ab_subsize[VERT_B]` (column-axis mirror of HORZ_B).
    VertB(Box<[LeafWinner; 3]>),
    /// A SPLIT child whose origin (`mi_row`/`mi_col`) is entirely off-frame at
    /// a partial edge superblock — the C's `pc_tree->split[idx]` for an
    /// out-of-bounds quadrant, which `write_modes_sb`/`encode_sb` never code
    /// (partition_search.c:1583, the `mi_row >= mi_rows || mi_col >= mi_cols`
    /// out). It carries no winner and is NEVER traversed: every walker
    /// (`encode_sb_dry`, `pack_sb`, `stamp_grid_from_tree`, `stamp_lf_tree`)
    /// tests the same frame-bound guard at entry and returns before inspecting
    /// it. It exists only so `Split`'s `[SbTree; 4]` can hold a placeholder for
    /// the trimmed quadrant instead of a bogus leaf.
    Absent,
}

impl SbTree {
    /// `cpi->intrabc_used` for this SB: did any leaf choose IntraBC? (KB-41
    /// root #7: C flips the frame's `allow_intrabc` header bit to 0 after the
    /// search when this is false frame-wide, encodeframe.c:2442.)
    pub fn any_intrabc(&self) -> bool {
        self.any_leaf(|winner| winner.use_intrabc)
    }

    pub(crate) fn any_leaf(&self, pred: fn(&LeafWinner) -> bool) -> bool {
        match self {
            SbTree::Absent => false,
            SbTree::Leaf(w) => pred(w),
            SbTree::Split(k) => k.iter().any(|child| child.any_leaf(pred)),
            SbTree::Horz(ws) | SbTree::Vert(ws) => ws.iter().any(pred),
            SbTree::Horz4(ws) | SbTree::Vert4(ws) => ws.iter().flatten().any(pred),
            SbTree::HorzA(ws) | SbTree::HorzB(ws) | SbTree::VertA(ws) | SbTree::VertB(ws) => {
                ws.iter().any(pred)
            }
        }
    }
}

/// `PARTITION_NONE` / `PARTITION_HORZ` / `PARTITION_VERT` /
/// `PARTITION_SPLIT` / `PARTITION_HORZ_4` / `PARTITION_VERT_4` C values.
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

/// `get_partition_subsize(bsize, PARTITION_SPLIT)` for the square sizes.
fn split_subsize(bsize: usize) -> usize {
    match bsize {
        3 => 0,
        6 => 3,
        9 => 6,
        12 => 9,
        15 => 12,
        _ => panic!("split_subsize: non-splittable square bsize {bsize}"),
    }
}

/// `encode_b` for one KEY intra leaf — see the module docs for the exact C
/// sequence. Mutates the recon planes, the CfL context (per-txb stores when
/// `store_y`), and stamps `state`'s entropy + txfm contexts. The partition
/// context stamp is [`encode_sb`]'s (`update_ext_partition_context` runs at
/// the node, not the leaf).
///
/// `output_enabled` mirrors C's `RUN_TYPE` through `av1_update_state`'s
/// tx_type_map plumbing (encodeframe_utils.c:217-231):
/// - `false` (C `DRY_RUN_NORMAL` — the search's context-propagation walks):
///   `xd->tx_type_map` ALIASES `ctx->tx_type_map`, so the per-txb
///   eob-0 -> DCT_DCT resets (encodemb.c:770-779) PERSIST into the stored
///   winner map — a later dry walk of the same leaf re-quantizes those txbs
///   as DCT_DCT, exactly as C does. Do not "fix" this by cloning: the
///   persistence is C behaviour.
/// - `true` (C `OUTPUT_ENABLED` — the SB-root winner walk, and the pack's
///   re-walk of the same tree): `av1_update_state` COPIES the ctx map into
///   the frame-level `mi_params.tx_type_map` and points `xd` at THAT, so the
///   resets land in the frame map and the winner's (ctx) map is left
///   untouched. Modelled with a transient clone. The port runs C's single
///   OUTPUT_ENABLED walk TWICE (the SB-root context/recon walk + the pack
///   re-walk); without the copy semantics the first walk's resets leaked
///   into the second walk's re-quant input, and a skip-winning txb (non-DCT
///   winner, eob 0) re-quantized as DCT_DCT with eob > 0 — the KB-4
///   bd10/bd12 mono coded-eob divergence.
///
/// `encode_superblock`'s inter-path CfL luma store (partition_search.c:580-583,
/// `!CONFIG_REALTIME_ONLY`):
/// `if (is_inter_block(mbmi) && !xd->is_chroma_ref && is_cfl_allowed(xd))
///  cfl_store_block(xd, mbmi->bsize, mbmi->tx_size);`
///
/// `is_inter_block` is TRUE for intra-block-copy (blockd.h:372:
///   `is_intrabc_block(mbmi) || ref_frame[0] > INTRA_FRAME`), so on a
///   screen-content frame an intrabc block that is NOT a chroma reference must
///   still publish its reconstructed luma to the CfL buffer — the later
/// chroma-reference sibling covering that luma reads it when it evaluates
/// `UV_CFL_PRED`. The intra path never reaches here (an intra non-chroma-ref
/// block stores per-txb inside the plane-0 walk, via `store_cfl_required`'s
/// `!is_chroma_ref => CFL_ALLOWED` arm), which is why this site was previously
/// documented as dead — true until the intrabc arm landed.
fn cfl_store_block_for_inter(
    env: &SbEncodeEnv,
    cfl: &mut aom_dsp::intra::cfl::CflCtx,
    recon_y: &[u16],
    ref_off_y: usize,
    winner: &LeafWinner,
    mi_row: i32,
    mi_col: i32,
) {
    let bsize = winner.bsize;
    let is_chroma_ref = is_chroma_reference(mi_row, mi_col, bsize, env.ss_x, env.ss_y);
    if env.monochrome
        || is_chroma_ref
        || !aom_dsp::entropy::partition::is_cfl_allowed(bsize, env.lossless, env.ss_x, env.ss_y)
    {
        return;
    }
    aom_dsp::intra::cfl::cfl_store_block(
        cfl,
        recon_y,
        ref_off_y,
        env.stride,
        bsize,
        winner.tx_size,
        mi_row,
        mi_col,
        env.mi_rows,
        env.mi_cols,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_b_intra_dry(
    env: &SbEncodeEnv,
    state: &mut TileCtxState,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    cfl: &mut CflCtx,
    winner: &mut LeafWinner,
    mi_row: i32,
    mi_col: i32,
    partition: usize,
    output_enabled: bool,
    refold_leaf_rdmult: bool,
) -> LeafEncodeOut {
    // `setup_block_rdmult` under a perceptual tune — WHERE `x->rdmult` is
    // re-folded depends on which C encode this call models (KB-59):
    //   * `encode_b` / `encode_b_nonrd` run their own
    //     `setup_block_rdmult(bsize)` (partition_search.c:1463 / :2132), and
    //     `rd_try_subblock`'s dry-run `encode_superblock` inherits the leaf
    //     fold its own setup left (:3172) — `refold_leaf_rdmult = true`.
    //   * the MID-STAGE dry-run `encode_superblock` inside
    //     `rectangular_partition_search` (:3644) and `av1_rd_use_partition`'s
    //     HORZ/VERT arms (:1916/:1951) runs with `x->rdmult` as
    //     `pick_sb_modes` left it — restored to the ENCLOSING square node's
    //     fold (partition_search.c:968), not the leaf's. The rect-stage
    //     trellis then picks different tail coefficients and commits a
    //     different recon, which the sibling sub-block's eval reads.
    //     `refold_leaf_rdmult = false` — the caller passes the node env.
    // Byte-inert when no tune is installed (node_env is the identity).
    let folded;
    let env = if refold_leaf_rdmult {
        folded = env.node_env(winner.bsize, mi_row, mi_col);
        &folded
    } else {
        env
    };
    let bsize = winner.bsize;
    let mi_w = MI_SIZE_WIDE_B[bsize];
    let mi_h = MI_SIZE_HIGH_B[bsize];
    // set_mi_row_col: neighbour availability (interior fixtures: all true).
    let up_available = mi_row > env.tile_row_start;
    let left_available = mi_col > env.tile_col_start;
    let mut chroma_up_available = up_available;
    let mut chroma_left_available = left_available;
    if env.ss_x != 0 && mi_w < 2 {
        chroma_left_available = (mi_col - 1) > env.tile_col_start;
    }
    if env.ss_y != 0 && mi_h < 2 {
        chroma_up_available = (mi_row - 1) > env.tile_row_start;
    }
    let is_chroma_ref = is_chroma_reference(mi_row, mi_col, bsize, env.ss_x, env.ss_y);

    // Rebuild the inter predictor from the stored reference before coding the
    // residual and stamping the entropy contexts.
    if winner.is_inter {
        let compound = crate::inter_rd::compound::Block::from_winner(winner);
        let obmc = winner
            .motion_mode
            .obmc
            .as_ref()
            .map(|neighbors| neighbors.predict(env));
        let mv = (winner.mv_row, winner.mv_col);
        let rf = env
            .ref_frame
            .and_then(|refs| refs[(winner.ref_frame0 - 1) as usize])
            .expect("an inter leaf needs its prediction reference");
        let bw = crate::tx_search::BLK_W_B[bsize];
        let bh = crate::tx_search::BLK_H_B[bsize];
        let ref_off_y = env.y_off(mi_row, mi_col);
        let a0 = mi_col as usize;
        let l0 = (mi_row & 31) as usize;
        // Luma: co-located copy, clipped to the recon's mi-aligned extent
        // (edge-replicated ref reads past the crop, matching the
        // border-extended reference C's MC reads).
        let px_x = mi_col as usize * 4;
        let px_y = mi_row as usize * 4;
        let (wy, hy) = if winner.skip_txfm {
            (
                bw.min((env.mi_cols as usize * 4).saturating_sub(px_x)),
                bh.min((env.mi_rows as usize * 4).saturating_sub(px_y)),
            )
        } else {
            (bw, bh)
        };
        {
            let mut pred = vec![0u16; bw * bh];
            if let Some(compound) = compound {
                compound.predict(env, (mi_row, mi_col), bsize, 0, &mut pred);
            } else {
                crate::inter_pred_enc::predict_inter_plane_with_warp(
                    rf,
                    0,
                    (px_x, px_y),
                    (bw, bh),
                    mv,
                    (0, 0),
                    winner.interp_filter,
                    env.bd,
                    winner.motion_mode.warp.as_ref(),
                    &mut pred,
                    bw,
                );
            }
            if let Some(obmc) = &obmc {
                obmc.blend(0, &mut pred, bw);
            }
            for r in 0..hy {
                recon_y[ref_off_y + r * env.stride..ref_off_y + r * env.stride + wy]
                    .copy_from_slice(&pred[r * bw..r * bw + wy]);
            }
        }
        if !winner.skip_txfm {
            let out = encode_b_inter_coeff(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                winner,
                mi_row,
                mi_col,
                is_chroma_ref,
                output_enabled,
                obmc.as_ref(),
            );
            cfl_store_block_for_inter(env, cfl, recon_y, ref_off_y, winner, mi_row, mi_col);
            return out;
        }

        // Reset luma coeff entropy context (skip → cul 0).
        state.above_ectx[0][a0..a0 + mi_w].fill(0);
        state.left_ectx[0][l0..l0 + mi_h].fill(0);

        let mut u_out = None;
        let mut v_out = None;
        if !env.monochrome && is_chroma_ref {
            let ref_off_uv = env.uv_off(mi_row, mi_col, bsize);
            let plane_bsize = get_plane_block_size(bsize, env.ss_x, env.ss_y);
            let (pmw, pmh) = (MI_SIZE_WIDE_B[plane_bsize], MI_SIZE_HIGH_B[plane_bsize]);
            // Padded plane-block extent (4x4 minimum for sub-8x8 luma) at the
            // COVERING position — the KB-15 skip-arm chroma-extent lesson.
            let (cw, ch) = (
                crate::tx_search::BLK_W_B[plane_bsize],
                crate::tx_search::BLK_H_B[plane_bsize],
            );
            let cpx_x = (((mi_col - (mi_col & env.ss_x as i32)) as usize) * 4) >> env.ss_x;
            let cpx_y = (((mi_row - (mi_row & env.ss_y as i32)) as usize) * 4) >> env.ss_y;
            let cwv = cw.min(((env.mi_cols as usize * 4) >> env.ss_x).saturating_sub(cpx_x));
            let chv = ch.min(((env.mi_rows as usize * 4) >> env.ss_y).saturating_sub(cpx_y));
            let au = (mi_col >> env.ss_x) as usize;
            let lu = ((mi_row & 31) >> env.ss_y) as usize;
            for (plane, recon) in [(1usize, &mut *recon_u), (2usize, &mut *recon_v)] {
                let mut cpred = vec![0u16; cw * ch];
                if let Some(compound) = compound {
                    compound.predict(env, (mi_row, mi_col), bsize, plane, &mut cpred);
                } else {
                    crate::inter_pred_enc::predict_inter_chroma(
                        rf,
                        env.ref_frame,
                        plane,
                        (cpx_x, cpx_y),
                        (cw, ch),
                        mv,
                        (env.ss_x, env.ss_y),
                        winner.interp_filter,
                        env.bd,
                        winner.sub8x8_chroma_motion,
                        winner.motion_mode.warp.as_ref(),
                        &mut cpred,
                    );
                }
                if let Some(obmc) = &obmc {
                    obmc.blend(plane, &mut cpred, cw);
                }
                for r in 0..chv {
                    recon[ref_off_uv + r * env.stride..ref_off_uv + r * env.stride + cwv]
                        .copy_from_slice(&cpred[r * cw..r * cw + cwv]);
                }
                state.above_ectx[plane][au..au + pmw].fill(0);
                state.left_ectx[plane][lu..lu + pmh].fill(0);
            }
            u_out = Some(EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0i8; 32],
                tl: [0i8; 32],
            });
            v_out = Some(EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0i8; 32],
                tl: [0i8; 32],
            });
        }
        // set_txfm_ctxs skip convention: ctx = block width/height in pixels.
        state.above_tctx[a0..a0 + mi_w].fill((mi_w * 4) as u8);
        state.left_tctx[l0..l0 + mi_h].fill((mi_h * 4) as u8);

        // encode_superblock's inter-path CfL luma store (self-gated:
        // chroma-ref / monochrome / !cfl_allowed are no-ops).
        cfl_store_block_for_inter(env, cfl, recon_y, ref_off_y, winner, mi_row, mi_col);

        return LeafEncodeOut {
            mi_row,
            mi_col,
            bsize,
            is_chroma_ref,
            store_y: false,
            y: EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0i8; 32],
                tl: [0i8; 32],
            },
            u: u_out,
            v: v_out,
        };
    }

    // Intra-block-copy leaf: predict from the recon at the DV, then (skip arm,
    // the only regime this port codes intrabc in — see rd_pick_intrabc_mode_sb)
    // reset the coeff entropy context to 0 and stamp the skip txfm context.
    // No residual, no coeff txbs. C: encode_superblock's inter arm +
    // av1_reset_entropy_context (skip) + set_txfm_ctxs(skip).
    if winner.use_intrabc {
        let bw = crate::tx_search::BLK_W_B[bsize];
        let bh = crate::tx_search::BLK_H_B[bsize];
        let ref_off_y = env.y_off(mi_row, mi_col);
        let a0 = mi_col as usize;
        let l0 = (mi_row & 31) as usize;
        let (fm_r, fm_c) = (winner.dv_row / 8, winner.dv_col / 8);
        // Luma: predict into scratch (reads recon at the DV), then commit.
        let mut pred = vec![0u16; bw * bh];
        crate::intrabc_search::intrabc_predict_luma(
            recon_y, ref_off_y, env.stride, fm_r, fm_c, &mut pred, bw, bw, bh,
        );
        for r in 0..bh {
            recon_y[ref_off_y + r * env.stride..ref_off_y + r * env.stride + bw]
                .copy_from_slice(&pred[r * bw..r * bw + bw]);
        }
        // --- COEFF arm (`!skip_txfm`): av1_encode_sb's inter path. Luma
        //     recurses on `inter_tx_size`, chroma is uniform; both reconstruct
        //     into the recon planes and stamp the real entropy contexts.
        if !winner.skip_txfm {
            let out = encode_b_inter_coeff(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                winner,
                mi_row,
                mi_col,
                is_chroma_ref,
                output_enabled,
                None,
            );
            cfl_store_block_for_inter(env, cfl, recon_y, ref_off_y, winner, mi_row, mi_col);
            return out;
        }

        // Reset luma coeff entropy context (skip → cul 0).
        state.above_ectx[0][a0..a0 + mi_w].fill(0);
        state.left_ectx[0][l0..l0 + mi_h].fill(0);

        let mut u_out = None;
        let mut v_out = None;
        if !env.monochrome && is_chroma_ref {
            let ref_off_uv = env.uv_off(mi_row, mi_col, bsize);
            let plane_bsize = get_plane_block_size(bsize, env.ss_x, env.ss_y);
            let (pmw, pmh) = (MI_SIZE_WIDE_B[plane_bsize], MI_SIZE_HIGH_B[plane_bsize]);
            // The chroma PLANE block is padded to a 4x4 minimum, so for sub-8x8
            // luma this is LARGER than `bw >> ss_x`: a 4x8 intrabc chroma-ref
            // covers the full 4x4 chroma, not a 2x4 strip. Sizing by `bw >> ss_x`
            // left the right chroma columns unwritten (the "128 default" island),
            // corrupting the DC-pred of the CfL block below it. Mirror the COEFF
            // arm (`encode_b_inter_coeff`), which already uses `plane_bsize`.
            let (cw, ch) = (
                crate::tx_search::BLK_W_B[plane_bsize],
                crate::tx_search::BLK_H_B[plane_bsize],
            );
            let au = (mi_col >> env.ss_x) as usize;
            let lu = ((mi_row & 31) >> env.ss_y) as usize;
            for (plane, recon) in [(1usize, &mut *recon_u), (2usize, &mut *recon_v)] {
                let mut cpred = vec![0u16; cw * ch];
                crate::intrabc_search::intrabc_predict_chroma(
                    recon,
                    ref_off_uv,
                    env.stride,
                    winner.dv_row,
                    winner.dv_col,
                    env.ss_x,
                    env.ss_y,
                    &mut cpred,
                    cw,
                    cw,
                    ch,
                    i32::from(env.bd),
                );
                for r in 0..ch {
                    recon[ref_off_uv + r * env.stride..ref_off_uv + r * env.stride + cw]
                        .copy_from_slice(&cpred[r * cw..r * cw + cw]);
                }
                state.above_ectx[plane][au..au + pmw].fill(0);
                state.left_ectx[plane][lu..lu + pmh].fill(0);
            }
            u_out = Some(EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0i8; 32],
                tl: [0i8; 32],
            });
            v_out = Some(EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0i8; 32],
                tl: [0i8; 32],
            });
        }
        // set_txfm_ctxs skip convention: ctx = block width/height in pixels.
        state.above_tctx[a0..a0 + mi_w].fill((mi_w * 4) as u8);
        state.left_tctx[l0..l0 + mi_h].fill((mi_h * 4) as u8);

        cfl_store_block_for_inter(env, cfl, recon_y, ref_off_y, winner, mi_row, mi_col);

        return LeafEncodeOut {
            mi_row,
            mi_col,
            bsize,
            is_chroma_ref,
            store_y: false,
            y: EncodeIntraPlaneOutcome {
                txbs: TxbsVec::new(),
                ta: [0i8; 32],
                tl: [0i8; 32],
            },
            u: u_out,
            v: v_out,
        };
    }

    // encode_superblock step 1: store_y = store_cfl_required(cm, xd).
    let store_y = store_cfl_required(env.monochrome, is_chroma_ref, winner.uv_mode);

    // Step 2, plane 0: av1_encode_intra_block_plane(AOM_PLANE_Y).
    let ref_off_y = env.y_off(mi_row, mi_col);
    let a0 = mi_col as usize;
    let l0 = (mi_row & 31) as usize;
    let mut above_y = [0i8; 32];
    let mut left_y = [0i8; 32];
    crate::tx_search::copy_ctx(&mut above_y, &state.above_ectx[0][a0..a0 + mi_w], mi_w);
    crate::tx_search::copy_ctx(&mut left_y, &state.left_ectx[0][l0..l0 + mi_h], mi_h);
    if let Some(dbg) = crate::tx_search::tx_dbg_target() {
        if (mi_row, mi_col) == dbg {
            aom_dsp::trace_out!(
                "[pseed] mi({},{}) bs{} a0={} l0={} above={:?} left={:?} oe={}",
                mi_row,
                mi_col,
                bsize,
                a0,
                l0,
                above_y,
                left_y,
                output_enabled as u8,
            );
        }
    }
    // The real per-txs_ctx table for THIS leaf's winner tx_size (uniform tx
    // only, so one lookup covers the whole leaf's luma plane).
    let y_tables = env.coeff_costs_y.tables(winner.tx_size);
    let y_env = EncodeIntraYEnv {
        frame_edge: env.frame_edge_for_block(bsize, mi_row, mi_col),
        sb_size: env.sb_size,
        bsize,
        mi_row,
        mi_col,
        up_available,
        left_available,
        tile_col_end: env.tile_col_end,
        tile_row_end: env.tile_row_end,
        partition,
        mi_cols: env.mi_cols,
        mi_rows: env.mi_rows,
        ref_off: ref_off_y,
        ref_stride: env.stride,
        src: env.src_y,
        src_off: ref_off_y,
        src_stride: env.stride,
        disable_edge_filter: env.disable_edge_filter,
        // Per-block luma edge filter (`get_intra_edge_filter_type(xd, plane=0)`),
        // recomputed at search time from the neighbour Y modes and carried on the
        // winner (KB-6) — NOT the frozen SB-level `env.filter_type`. KB-2 fixed
        // the luma SEARCH; this fixes the luma RE-ENCODE (the coded-bytes path),
        // mirroring the #26 chroma fix.
        filter_type: winner.luma_edge_filter_type,
        mode: winner.mode,
        angle_delta: winner.angle_delta_y,
        use_filter_intra: winner.use_filter_intra,
        filter_intra_mode: winner.filter_intra_mode,
        tx_size: winner.tx_size,
        skip_txfm: winner.skip_txfm,
        lossless: env.lossless,
        reduced_tx_set_used: env.reduced_tx_set_used,
        bd: env.bd,
        rows: env.rows_y,
        rdmult: env.rdmult,
        sharpness: env.sharpness,
        coeff_costs: &y_tables,
        enable_optimize_b: env.enable_optimize_b,
        // C's `dry_run == OUTPUT_ENABLED` (tokenize.h) — the pack/winner walk
        // passes `output_enabled = true`, the search's DRY_RUN_NORMAL context
        // propagation passes `false`. Byte-inert for NO/FULL/NO_ESTIMATE_YRD
        // trellis (is_trellis_used is flag-independent there — every existing
        // gate); load-bearing ONLY for FINAL_PASS_TRELLIS_OPT
        // (--disable-trellis-quant=2), where the final pack must trellis and
        // the search must not (init_rd_sf, is_trellis_used, encodemb.h:153).
        dry_run_output_enabled: output_enabled,
        above_ctx: &above_y[..mi_w],
        left_ctx: &left_y[..mi_h],
        qm_level: env.qm_levels.map(|l| l[0]),
        palette: winner
            .palette_y
            .as_ref()
            .map(|p| crate::tx_search::PaletteYrd {
                colors: &p.colors,
                size: p.size,
                map: &p.color_map,
                map_stride: crate::tx_search::BLK_W_B[bsize],
            }),
        tune: env.tune,
    };
    if crate::tx_search::tx_dbg_target().is_some_and(|(r, c)| r == mi_row && c == mi_col) {
        aom_dsp::trace_out!(
            "[pcommit-pre] mi({},{}) bs{} ttm_pre={:?}",
            mi_row,
            mi_col,
            bsize,
            winner.tx_type_map
        );
    }
    let y_out = if output_enabled {
        // OUTPUT_ENABLED: the eob-0 -> DCT_DCT resets land in the frame-map
        // copy (transient here — the pack writes tx_type syntax only for
        // eob > 0 txbs, whose entries the reset never touches), and the
        // winner's map keeps the state the search left it in. See the fn doc.
        let mut frame_tx_type_map = winner.tx_type_map.clone();
        encode_intra_block_plane_y(
            &y_env,
            recon_y,
            &mut frame_tx_type_map,
            if store_y { Some(cfl) } else { None },
        )
    } else {
        // DRY_RUN_NORMAL: alias — the resets persist into the winner map.
        encode_intra_block_plane_y(
            &y_env,
            recon_y,
            &mut winner.tx_type_map,
            if store_y { Some(cfl) } else { None },
        )
    };
    if crate::tx_search::tx_dbg_target().is_some_and(|(r, c)| r == mi_row && c == mi_col) {
        let bw = crate::tx_search::BLK_W_B[bsize];
        let bh = crate::tx_search::BLK_H_B[bsize];
        let off = env.y_off(mi_row, mi_col);
        let mut rh = 0u64;
        let mut col = String::new();
        for r in 0..bh.min(16) {
            let v = recon_y[off + r * env.stride + bw - 1];
            rh = rh.wrapping_mul(31).wrapping_add(v as u64);
            col.push_str(&format!(" {}", v));
        }
        aom_dsp::trace_out!(
            "[pcommit] mi({},{}) bs{} mode={} tx={} out={} rh={:x} rcol:{} ay={:?} ly={:?} ttm={:?} rdm={} ad={} fi={} ef={}",
            mi_row,
            mi_col,
            bsize,
            winner.mode,
            winner.tx_size,
            output_enabled as u8,
            rh,
            col,
            above_y,
            left_y,
            winner.tx_type_map,
            env.rdmult,
            winner.angle_delta_y,
            winner.use_filter_intra as u8,
            winner.luma_edge_filter_type
        );
    }

    // Step 2, planes 1/2 (early return inside the C when !is_chroma_ref).
    let mut u_out = None;
    let mut v_out = None;
    let uv_tx = av1_get_tx_size_uv(bsize, env.lossless, env.ss_x, env.ss_y);
    if !env.monochrome && is_chroma_ref {
        let ref_off_uv = env.uv_off(mi_row, mi_col, bsize);
        let plane_bsize = get_plane_block_size(bsize, env.ss_x, env.ss_y);
        let (pmw, pmh) = (MI_SIZE_WIDE_B[plane_bsize], MI_SIZE_HIGH_B[plane_bsize]);
        let au = (mi_col >> env.ss_x) as usize;
        let lu = ((mi_row & 31) >> env.ss_y) as usize;
        let mut above_u = [0i8; 32];
        let mut left_u = [0i8; 32];
        let mut above_v = [0i8; 32];
        let mut left_v = [0i8; 32];
        crate::tx_search::copy_ctx(&mut above_u, &state.above_ectx[1][au..au + pmw], pmw);
        crate::tx_search::copy_ctx(&mut left_u, &state.left_ectx[1][lu..lu + pmh], pmh);
        crate::tx_search::copy_ctx(&mut above_v, &state.above_ectx[2][au..au + pmw], pmw);
        crate::tx_search::copy_ctx(&mut left_v, &state.left_ectx[2][lu..lu + pmh], pmh);
        // The real per-txs_ctx table for THIS leaf's uniform UV tx_size.
        let uv_tables = env.coeff_costs_uv.tables(uv_tx);
        let uv_env = UvRdEnv {
            frame_edge: y_env.frame_edge,
            sb_size: env.sb_size,
            bsize,
            mi_row,
            mi_col,
            chroma_up_available,
            chroma_left_available,
            tile_col_end: env.tile_col_end,
            tile_row_end: env.tile_row_end,
            partition,
            mi_cols: env.mi_cols,
            mi_rows: env.mi_rows,
            ss_x: env.ss_x,
            ss_y: env.ss_y,
            ref_off: [ref_off_uv, ref_off_uv],
            ref_stride: env.stride,
            src_u: env.src_u,
            src_v: env.src_v,
            src_off: [ref_off_uv, ref_off_uv],
            src_stride: env.stride,
            disable_edge_filter: env.disable_edge_filter,
            // Per-block chroma edge filter (`get_intra_edge_filter_type(xd,
            // plane=1)`), recomputed at search time from the chroma
            // neighbours' UV modes and carried on the winner — NOT the frozen
            // SB-level `env.filter_type` (which only ever held 0 and mis-
            // predicted chroma when an above/left UV neighbour was SMOOTH).
            filter_type: winner.uv_edge_filter_type,
            // The luma-winner fields feed the RD tx-type MASK only — the
            // encode arm derives its tx type from uv_mode alone. Threaded
            // for completeness.
            luma_mode: winner.mode,
            luma_use_fi: winner.use_filter_intra,
            luma_fi_mode: winner.filter_intra_mode,
            luma_palette_active: winner.palette_y.is_some(),
            lossless: env.lossless,
            reduced_tx_set_used: env.reduced_tx_set_used,
            bd: env.bd,
            rows_u: env.rows_u,
            rows_v: env.rows_v,
            rdmult: env.rdmult,
            coeff_costs: &uv_tables,
            tx_type_costs: env.tx_type_costs,
            above_ctx: [&above_u[..pmw], &above_v[..pmw]],
            left_ctx: [&left_u[..pmh], &left_v[..pmh]],
            qm_levels: env.qm_levels,
        };
        let uv_winner = UvWinner {
            uv_mode: winner.uv_mode,
            angle_delta_uv: winner.angle_delta_uv,
            cfl_alpha_idx: winner.cfl_alpha_idx,
            cfl_alpha_signs: winner.cfl_alpha_signs,
            palette: winner.palette_uv.as_ref().map(|p| {
                let (pw, _, _, _) = crate::palette_search::chroma_block_dims(
                    bsize,
                    mi_row,
                    mi_col,
                    env.mi_rows,
                    env.mi_cols,
                    env.ss_x,
                    env.ss_y,
                );
                crate::intra_uv_rd::PaletteUvPred {
                    colors_u: &p.colors_u,
                    colors_v: &p.colors_v,
                    size: p.size,
                    map: &p.color_map,
                    map_stride: pw,
                }
            }),
        };
        let prm = UvEncodeParams {
            tx_size: uv_tx,
            skip_txfm: winner.skip_txfm,
            sharpness: env.sharpness,
            enable_optimize_b: env.enable_optimize_b,
            // See the luma `dry_run_output_enabled` note above: `output_enabled`
            // is C's OUTPUT_ENABLED flag; only FINAL_PASS_TRELLIS_OPT reads it
            // (the chroma final pack must trellis, the search must not).
            dry_run_output_enabled: output_enabled,
            use_chroma_trellis_rd_mult: env.use_chroma_trellis_rd_mult,
            tune: env.tune,
        };
        u_out = Some(encode_intra_block_plane_uv(
            &uv_env, &uv_winner, &prm, 1, recon_u, cfl,
        ));
        v_out = Some(encode_intra_block_plane_uv(
            &uv_env, &uv_winner, &prm, 2, recon_v, cfl,
        ));
    }

    // Steps 4+6: `av1_update_intra_mb_txb_context` + `set_txfm_ctxs` — the
    // persistent entropy-context stamps, shared verbatim with `pack_leaf`'s
    // replay arm via `stamp_leaf_ctx`.
    let mut out = LeafEncodeOut {
        mi_row,
        mi_col,
        bsize,
        is_chroma_ref,
        store_y,
        y: y_out,
        u: u_out,
        v: v_out,
    };
    stamp_leaf_ctx(env, state, winner, &mut out, output_enabled);
    out
}

/// `encode_b_intra_dry`'s steps 4+6, factored so `pack_leaf`'s replay arm
/// runs the IDENTICAL persistent-context walk on retained
/// [`LeafWinner::replay`] txbs — `av1_update_intra_mb_txb_context` (the
/// DRY_RUN block: the tokenize `(txb_skip_ctx, dc_sign_ctx)` derive + the
/// edge-clipped `av1_set_entropy_contexts` cul stamps) then `set_txfm_ctxs`.
/// Under replay the per-txb derive rewrites the cached pair with
/// recomputed-identical values (the pack's persistent arrays carry the same
/// stamp sequence the encode left), and the `cul == txb_entropy_ctx`
/// assertion stays live on the retained data.
pub(crate) fn stamp_leaf_ctx(
    env: &SbEncodeEnv,
    state: &mut TileCtxState,
    winner: &LeafWinner,
    out: &mut LeafEncodeOut,
    // The caller's RUN_TYPE — read only by the `pectxw` debug trace (the
    // stamps themselves are flag-independent); `true` under replay.
    output_enabled: bool,
) {
    let bsize = out.bsize;
    let mi_row = out.mi_row;
    let mi_col = out.mi_col;
    let mi_w = MI_SIZE_WIDE_B[bsize];
    let mi_h = MI_SIZE_HIGH_B[bsize];
    let a0 = mi_col as usize;
    let l0 = (mi_row & 31) as usize;
    let is_chroma_ref = out.is_chroma_ref;
    let uv_tx = av1_get_tx_size_uv(bsize, env.lossless, env.ss_x, env.ss_y);
    let y_out = &mut out.y;
    let u_out = &mut out.u;
    let v_out = &mut out.v;

    // Step 4: av1_update_intra_mb_txb_context at DRY_RUN — the tile-level
    // entropy-context stamps (cul_level recomputed from the final qcoeff,
    // tx types re-read per av1_get_tx_type: the Y map AFTER the eob-0
    // resets / the UV arm). skip_txfm reset arm dead (KEY intra skip == 0).
    debug_assert!(!winner.skip_txfm, "KEY intra skip_txfm is 0");
    {
        // Plane 0.
        let (txw_u, txh_u) = (TXS_W[winner.tx_size] >> 2, TXS_H[winner.tx_size] >> 2);
        let map_stride = mi_w;
        // The Y encode produced txbs for the VISIBLE tx blocks only (the
        // frame-edge `max_block_wide/high` clip); iterate the same range so
        // `k` stays in `y_out.txbs` bounds and the entropy-context stamp
        // covers exactly the coded (in-frame) tx blocks, matching C's
        // edge-clipped `av1_set_entropy_contexts`. Map stride stays full.
        let bwv = mi_w.min((env.mi_cols - mi_col).max(0) as usize);
        let bhv = mi_h.min((env.mi_rows - mi_row).max(0) as usize);
        // mu-64 chunk walk (the tokenize `av1_tokenize_sb_vartx` is plane-outer
        // but 64-chunked within each plane): `k` must advance in the SAME
        // chunk-major order `encode_intra_block_plane_y` produced the txbs, so
        // the persistent-context stamp + the cached-ctx overwrite land on the
        // right txb. Luma mu = 16; one chunk (byte-identical) for bsize <= 64.
        let mu_w = MI_SIZE_WIDE_B[12].min(bwv); // BLOCK_64X64
        let mu_h = MI_SIZE_HIGH_B[12].min(bhv);
        let mut k = 0usize;
        let mut chunk_r = 0usize;
        while chunk_r < bhv {
            let unit_h = (chunk_r + mu_h).min(bhv);
            let mut chunk_c = 0usize;
            while chunk_c < bwv {
                let unit_w = (chunk_c + mu_w).min(bwv);
                let mut blk_row = chunk_r;
                while blk_row < unit_h {
                    let mut blk_col = chunk_c;
                    while blk_col < unit_w {
                        let tt = crate::encode_intra::get_tx_type_y(
                            env.lossless,
                            winner.tx_size,
                            &winner.tx_type_map,
                            map_stride,
                            blk_row,
                            blk_col,
                        );
                        // C's tokenize (`av1_update_and_record_txb_context`,
                        // encodetxb.c, OUTPUT_ENABLED arm) derives the WRITE-side
                        // `(txb_skip_ctx, dc_sign_ctx)` from the PERSISTENT
                        // above/left entropy arrays — whose within-leaf state at this
                        // point carries the earlier txbs' edge-CLIPPED
                        // `av1_set_entropy_contexts` stamps — and caches it in
                        // `cb_coef_buff->entropy_ctx` for `av1_write_coeffs_txb`. The
                        // encode walk's local ta/tl (full-footprint
                        // `av1_set_txb_context` stamps) feed ONLY the trellis. For
                        // interior txbs the two derivations agree (no clip); at a
                        // frame-edge txb whose within-leaf neighbour footprint spans
                        // the visible boundary they can differ — the tail-zeroed
                        // cells drop out of the dc-sign SUM (and the skip-ctx OR).
                        // KB-6 196² cq48: txb blk(8,0) of the mi(0,48) 32×64 leaf read
                        // dc_sign = left(-4) + above(+4 full-stamp) = 0 → ctx 0 in the
                        // port vs C's left(-4) + above(+2 clipped) = -2 → ctx 1 — the
                        // DC-sign symbol went to a different cdf row, diverging the
                        // bits mid-tile with IDENTICAL search decisions. Overwrite the
                        // cached pair with the tokenize-derived one; the pack writes
                        // with these rows (pack.rs `pack_plane_coeffs`).
                        let (tok_tsc, tok_dsc) = get_txb_ctx(
                            bsize,
                            winner.tx_size,
                            0,
                            &state.above_ectx[0][a0 + blk_col..],
                            &state.left_ectx[0][l0 + blk_row..],
                        );
                        {
                            let t = &mut y_out.txbs[k];
                            t.txb_skip_ctx = tok_tsc as usize;
                            // C caches dc_sign_ctx only when the DC (tcoeff[0]) is
                            // nonzero (`entropy_ctx[block] |= dc_sign_ctx << 4`);
                            // otherwise the cached field stays 0 (and the writer
                            // never reads it — no DC sign symbol is coded).
                            t.dc_sign_ctx = if t.qcoeff().first().copied().unwrap_or(0) != 0 {
                                tok_dsc as usize
                            } else {
                                0
                            };
                        }
                        let txb = &y_out.txbs[k];
                        let cul =
                            txb_entropy_context(txb.qcoeff(), winner.tx_size, tt, txb.eob as usize);
                        // The recompute equals the encode walk's stored ctx: eob==0
                        // gives 0 under any scan, and eob>0 txbs kept their map type
                        // (only eob-0 origins reset to DCT).
                        debug_assert_eq!(cul, txb.txb_entropy_ctx, "tokenize cul == encode ctx");
                        // av1_set_entropy_contexts (blockd.c:29): interior txbs memset
                        // the FULL tx footprint with the cul; at a frame edge the
                        // beyond-visible TAIL of the footprint is memset to ZERO
                        // (`memset(a + above_contexts, 0, txs_wide - above_contexts)`,
                        // both the mb_to_right_edge/above and mb_to_bottom_edge/left
                        // arms — with cul==0 the else arm zeroes the full width, same
                        // result). Stamping the cul across the tail instead poisons
                        // out-of-frame columns/rows that a LATER edge block's
                        // full-footprint `get_txb_ctx` read ORs in, flipping its
                        // txb_skip_ctx (KB-6 196x196: phantom cul at mi cols 50-51
                        // shifted SB(32,48)'s skip ctx 1->3, +3 bits, stream desync).
                        let vis_w = txw_u.min(bwv - blk_col);
                        let vis_h = txh_u.min(bhv - blk_row);
                        for (i, x) in state.above_ectx[0][a0 + blk_col..a0 + blk_col + txw_u]
                            .iter_mut()
                            .enumerate()
                        {
                            *x = if i < vis_w { cul as i8 } else { 0 };
                        }
                        for (i, x) in state.left_ectx[0][l0 + blk_row..l0 + blk_row + txh_u]
                            .iter_mut()
                            .enumerate()
                        {
                            *x = if i < vis_h { cul as i8 } else { 0 };
                        }
                        if let Some(dbg) = crate::tx_search::tx_dbg_target() {
                            if (mi_row, mi_col) == dbg {
                                aom_dsp::trace_out!(
                                    "[pectxw] mi({},{}) blk({},{}) cul={} -> a[{}..{}] l[{}..{}] vish={} visw={} oe={}",
                                    mi_row,
                                    mi_col,
                                    blk_row,
                                    blk_col,
                                    cul,
                                    a0 + blk_col,
                                    a0 + blk_col + txw_u,
                                    l0 + blk_row,
                                    l0 + blk_row + txh_u,
                                    vis_h,
                                    vis_w,
                                    output_enabled as u8,
                                );
                            }
                        }
                        k += 1;
                        blk_col += txw_u;
                    }
                    blk_row += txh_u;
                }
                chunk_c += mu_w;
            }
            chunk_r += mu_h;
        }
        debug_assert_eq!(k, y_out.txbs.len());
        // Planes 1/2 (the C loop breaks when !is_chroma_ref).
        if !env.monochrome && is_chroma_ref {
            let plane_bsize = get_plane_block_size(bsize, env.ss_x, env.ss_y);
            // Iterate only the VISIBLE chroma tx blocks (frame-edge
            // `max_block_wide/high` clip WITH chroma subsampling), matching the
            // UV encode's txb count so `k` stays in `out.txbs` bounds and the
            // entropy-context stamp covers exactly the coded (in-frame) tx
            // blocks — mirrors `encode_intra_block_plane_uv`. Interior blocks
            // return the full plane block; the context arrays stay full size.
            let (pmw, pmh, _, _) = max_block_units(
                env.mi_cols,
                env.mi_rows,
                mi_col,
                mi_row,
                MI_SIZE_WIDE_B[bsize] as i32,
                MI_SIZE_HIGH_B[bsize] as i32,
                MI_SIZE_WIDE_B[plane_bsize] * 4,
                MI_SIZE_HIGH_B[plane_bsize] * 4,
                env.ss_x,
                env.ss_y,
            );
            let (ptxw_u, ptxh_u) = (TXS_W[uv_tx] >> 2, TXS_H[uv_tx] >> 2);
            let au = (mi_col >> env.ss_x) as usize;
            let lu = ((mi_row & 31) >> env.ss_y) as usize;
            let uv_tt = crate::tx_search::uv_intra_tx_type(
                winner.uv_mode,
                env.lossless,
                uv_tx,
                env.reduced_tx_set_used,
            );
            // Chroma mu-64 chunk unit (get_plane_block_size(BLOCK_64X64, ss),
            // encodemb.c:560-561): chunk-major to match the chunk-major chroma
            // txb arrays. One chunk (byte-identical) for a chroma block <= 64.
            let uv_unit_bsize = get_plane_block_size(12, env.ss_x, env.ss_y);
            let cmu_w = MI_SIZE_WIDE_B[uv_unit_bsize].min(pmw);
            let cmu_h = MI_SIZE_HIGH_B[uv_unit_bsize].min(pmh);
            for (plane, out) in [(1usize, u_out.as_mut()), (2usize, v_out.as_mut())] {
                let out = out.expect("chroma-ref leaf has uv outcomes");
                let mut k = 0usize;
                let mut chunk_r = 0usize;
                while chunk_r < pmh {
                    let unit_h = (chunk_r + cmu_h).min(pmh);
                    let mut chunk_c = 0usize;
                    while chunk_c < pmw {
                        let unit_w = (chunk_c + cmu_w).min(pmw);
                        let mut blk_row = chunk_r;
                        while blk_row < unit_h {
                            let mut blk_col = chunk_c;
                            while blk_col < unit_w {
                                // Tokenize-derived WRITE ctx from the persistent
                                // (clipped-stamp) arrays — see the plane-0 stamp
                                // above for the C mapping + KB-6 mechanism.
                                let (tok_tsc, tok_dsc) = get_txb_ctx(
                                    plane_bsize,
                                    uv_tx,
                                    plane,
                                    &state.above_ectx[plane][au + blk_col..],
                                    &state.left_ectx[plane][lu + blk_row..],
                                );
                                {
                                    let t = &mut out.txbs[k];
                                    t.txb_skip_ctx = tok_tsc as usize;
                                    t.dc_sign_ctx = if t.qcoeff().first().copied().unwrap_or(0) != 0
                                    {
                                        tok_dsc as usize
                                    } else {
                                        0
                                    };
                                }
                                let txb = &out.txbs[k];
                                let cul = txb_entropy_context(
                                    txb.qcoeff(),
                                    uv_tx,
                                    uv_tt,
                                    txb.eob as usize,
                                );
                                debug_assert_eq!(
                                    cul, txb.txb_entropy_ctx,
                                    "uv tokenize cul == encode ctx"
                                );
                                // av1_set_entropy_contexts edge arms (see the luma
                                // stamp above): the beyond-visible tail of the tx
                                // footprint is ZERO, not the cul.
                                let vis_w = ptxw_u.min(pmw - blk_col);
                                let vis_h = ptxh_u.min(pmh - blk_row);
                                for (i, x) in state.above_ectx[plane]
                                    [au + blk_col..au + blk_col + ptxw_u]
                                    .iter_mut()
                                    .enumerate()
                                {
                                    *x = if i < vis_w { cul as i8 } else { 0 };
                                }
                                for (i, x) in state.left_ectx[plane]
                                    [lu + blk_row..lu + blk_row + ptxh_u]
                                    .iter_mut()
                                    .enumerate()
                                {
                                    *x = if i < vis_h { cul as i8 } else { 0 };
                                }
                                k += 1;
                                blk_col += ptxw_u;
                            }
                            blk_row += ptxh_u;
                        }
                        chunk_c += cmu_w;
                    }
                    chunk_r += cmu_h;
                }
                debug_assert_eq!(k, out.txbs.len());
            }
        }
    }

    // Step 6: mbmi->tx_size stays (intra: (bsize > 4x4) ? tx_size : TX_4X4 —
    // a no-op for picked winners) + set_txfm_ctxs(tx_size, mi_w, mi_h, 0).
    // C: `(bsize > BLOCK_4X4) ? tx_size : TX_4X4` (BLOCK_4X4 == 0); a 4x4
    // winner's tx_size is TX_4X4 already, so this is a no-op for picked
    // winners (asserted).
    let final_tx = if bsize > 0 { winner.tx_size } else { 0 };
    debug_assert_eq!(
        final_tx, winner.tx_size,
        "picked winners already satisfy the stamp"
    );
    for x in state.above_tctx[a0..a0 + mi_w].iter_mut() {
        *x = TXS_W[final_tx] as u8;
    }
    for x in state.left_tctx[l0..l0 + mi_h].iter_mut() {
        *x = TXS_H[final_tx] as u8;
    }
}

/// `encode_sb_dry`'s per-leaf output disposition. On the OUTPUT_ENABLED
/// winner walk (`retain`) an ordinary intra leaf's coded payload stays ON
/// the winner as [`LeafWinner::replay`] — `pack_leaf`'s replay arm re-stamps
/// the persistent contexts and writes the retained coefficient tokens
/// instead of re-running predict/transform/quantize/trellis (C's
/// `write_modes_b` reads `cb_coef_buff` for exactly this). Inter/intrabc
/// leaves carry no replay contract (their pack side effects differ), and
/// DRY_RUN walks (`!retain`) keep the old `leaves` semantics — the
/// `encode_sb_diff` gate runs DRY_RUN and still sees every output.
fn finish_leaf_out(
    out: LeafEncodeOut,
    w: &mut LeafWinner,
    leaves: &mut Vec<LeafEncodeOut>,
    retain: bool,
) {
    if retain && !w.is_inter && !w.use_intrabc {
        w.replay = Some(RetainedLeaf::compact(&out));
    } else {
        leaves.push(out);
    }
}

/// `encode_sb` over a NONE/SPLIT tree — see the module docs. Under
/// `output_enabled` each ordinary intra leaf's output is retained on the
/// winner as [`LeafWinner::replay`] (pack's replay source — see
/// [`finish_leaf_out`]); every other leaf's output is appended to `leaves`
/// in walk order. `output_enabled` selects C's
/// `RUN_TYPE` tx_type_map semantics per leaf — see [`encode_b_intra_dry`]:
/// `false` for the search's DRY_RUN context-propagation walks (winner-map
/// resets persist, C's ctx alias), `true` for the SB-root winner walk and
/// the pack re-walk (C's OUTPUT_ENABLED frame-map copy; winner maps stay
/// as the search left them).
#[allow(clippy::too_many_arguments)]
pub fn encode_sb_dry(
    env: &SbEncodeEnv,
    state: &mut TileCtxState,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    cfl: &mut CflCtx,
    tree: &mut SbTree,
    mi_row: i32,
    mi_col: i32,
    bsize: usize,
    leaves: &mut Vec<LeafEncodeOut>,
    output_enabled: bool,
) {
    if mi_row >= env.mi_rows || mi_col >= env.mi_cols {
        return;
    }
    let hbs = (MI_SIZE_WIDE_B[bsize] / 2) as i32;
    let (partition, subsize) = match tree {
        SbTree::Leaf(_) => (PARTITION_NONE, bsize),
        SbTree::Split(_) => (PARTITION_SPLIT, split_subsize(bsize)),
        SbTree::Horz(_) => (
            PARTITION_HORZ,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_HORZ) as usize,
        ),
        SbTree::Vert(_) => (
            PARTITION_VERT,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_VERT) as usize,
        ),
        SbTree::Horz4(_) => (
            PARTITION_HORZ_4,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_HORZ_4) as usize,
        ),
        SbTree::Vert4(_) => (
            PARTITION_VERT_4,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_VERT_4) as usize,
        ),
        SbTree::HorzA(_) => (
            PARTITION_HORZ_A,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_HORZ_A) as usize,
        ),
        SbTree::HorzB(_) => (
            PARTITION_HORZ_B,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_HORZ_B) as usize,
        ),
        SbTree::VertA(_) => (
            PARTITION_VERT_A,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_VERT_A) as usize,
        ),
        SbTree::VertB(_) => (
            PARTITION_VERT_B,
            aom_dsp::entropy::partition::get_partition_subsize(bsize, PARTITION_VERT_B) as usize,
        ),
        // Off-frame placeholder: unreachable here (the entry guard returned
        // for its off-frame origin), but the match must be exhaustive.
        SbTree::Absent => return,
    };
    debug_assert_ne!(subsize, 255, "tree subsize is valid by construction");
    // !dry_run partition-CDF update: pack stage (skipped at DRY_RUN).
    match tree {
        SbTree::Leaf(w) => {
            debug_assert_eq!(w.bsize, bsize, "leaf winner bsize == tree subsize");
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                w,
                mi_row,
                mi_col,
                PARTITION_NONE as usize,
                output_enabled,
                true,
            );
            finish_leaf_out(out, w, leaves, output_enabled);
        }
        SbTree::Split(children) => {
            for (idx, child) in children.iter_mut().enumerate() {
                let y = mi_row + ((idx as i32) >> 1) * hbs;
                let x = mi_col + ((idx as i32) & 1) * hbs;
                encode_sb_dry(
                    env,
                    state,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    child,
                    y,
                    x,
                    subsize,
                    leaves,
                    output_enabled,
                );
            }
        }
        SbTree::Horz(subs) => {
            // encode_sb PARTITION_HORZ (:1637-1644): sub-0 at the origin,
            // sub-1 at (mi_row + hbs, mi_col) gated by the frame bound.
            let [s0, s1] = &mut **subs;
            debug_assert_eq!(s0.bsize, subsize, "horz winner bsize == subsize");
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_HORZ as usize,
                output_enabled,
                true,
            );
            finish_leaf_out(out, s0, leaves, output_enabled);
            if mi_row + hbs < env.mi_rows {
                debug_assert_eq!(s1.bsize, subsize, "horz winner bsize == subsize");
                let out = encode_b_intra_dry(
                    env,
                    state,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s1,
                    mi_row + hbs,
                    mi_col,
                    PARTITION_HORZ as usize,
                    output_enabled,
                    true,
                );
                finish_leaf_out(out, s1, leaves, output_enabled);
            }
        }
        SbTree::Vert(subs) => {
            // encode_sb PARTITION_VERT (:1629-1636): sub-0 at the origin,
            // sub-1 at (mi_row, mi_col + hbs) gated by the frame bound.
            let [s0, s1] = &mut **subs;
            debug_assert_eq!(s0.bsize, subsize, "vert winner bsize == subsize");
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_VERT as usize,
                output_enabled,
                true,
            );
            finish_leaf_out(out, s0, leaves, output_enabled);
            if mi_col + hbs < env.mi_cols {
                debug_assert_eq!(s1.bsize, subsize, "vert winner bsize == subsize");
                let out = encode_b_intra_dry(
                    env,
                    state,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s1,
                    mi_row,
                    mi_col + hbs,
                    PARTITION_VERT as usize,
                    output_enabled,
                    true,
                );
                finish_leaf_out(out, s1, leaves, output_enabled);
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
                debug_assert_eq!(s.bsize, subsize, "horz4 winner bsize == subsize");
                let out = encode_b_intra_dry(
                    env,
                    state,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    this_mi_row,
                    mi_col,
                    PARTITION_HORZ_4 as usize,
                    output_enabled,
                    true,
                );
                finish_leaf_out(out, s, leaves, output_enabled);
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
                debug_assert_eq!(s.bsize, subsize, "vert4 winner bsize == subsize");
                let out = encode_b_intra_dry(
                    env,
                    state,
                    recon_y,
                    recon_u,
                    recon_v,
                    cfl,
                    s,
                    mi_row,
                    this_mi_col,
                    PARTITION_VERT_4 as usize,
                    output_enabled,
                    true,
                );
                finish_leaf_out(out, s, leaves, output_enabled);
            }
        }
        SbTree::HorzA(subs) => {
            // encode_sb PARTITION_HORZ_A (:1652-1660): no frame-bound gating
            // on any sub-block (AB is interior-only by construction — module
            // docs on the SbTree::HorzA variant).
            let bsize2 = split_subsize(bsize);
            let [s0, s1, s2] = &mut **subs;
            debug_assert_eq!(s0.bsize, bsize2);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_HORZ_A as usize,
                output_enabled,
                true,
            );
            finish_leaf_out(out, s0, leaves, output_enabled);
            debug_assert_eq!(s1.bsize, bsize2);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s1,
                mi_row,
                mi_col + hbs,
                PARTITION_HORZ_A as usize,
                output_enabled,
                true,
            );
            finish_leaf_out(out, s1, leaves, output_enabled);
            debug_assert_eq!(s2.bsize, subsize);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s2,
                mi_row + hbs,
                mi_col,
                PARTITION_HORZ_A as usize,
                output_enabled,
                true,
            );
            finish_leaf_out(out, s2, leaves, output_enabled);
        }
        SbTree::HorzB(subs) => {
            // encode_sb PARTITION_HORZ_B (:1661-1667).
            let bsize2 = split_subsize(bsize);
            let [s0, s1, s2] = &mut **subs;
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_HORZ_B as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s0.bsize, subsize);
            finish_leaf_out(out, s0, leaves, output_enabled);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s1,
                mi_row + hbs,
                mi_col,
                PARTITION_HORZ_B as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s1.bsize, bsize2);
            finish_leaf_out(out, s1, leaves, output_enabled);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s2,
                mi_row + hbs,
                mi_col + hbs,
                PARTITION_HORZ_B as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s2.bsize, bsize2);
            finish_leaf_out(out, s2, leaves, output_enabled);
        }
        SbTree::VertA(subs) => {
            // encode_sb PARTITION_VERT_A (:1668-1676): column-axis mirror of
            // HORZ_A.
            let bsize2 = split_subsize(bsize);
            let [s0, s1, s2] = &mut **subs;
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_VERT_A as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s0.bsize, bsize2);
            finish_leaf_out(out, s0, leaves, output_enabled);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s1,
                mi_row + hbs,
                mi_col,
                PARTITION_VERT_A as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s1.bsize, bsize2);
            finish_leaf_out(out, s1, leaves, output_enabled);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s2,
                mi_row,
                mi_col + hbs,
                PARTITION_VERT_A as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s2.bsize, subsize);
            finish_leaf_out(out, s2, leaves, output_enabled);
        }
        SbTree::VertB(subs) => {
            // encode_sb PARTITION_VERT_B (:1677-1684): column-axis mirror of
            // HORZ_B.
            let bsize2 = split_subsize(bsize);
            let [s0, s1, s2] = &mut **subs;
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s0,
                mi_row,
                mi_col,
                PARTITION_VERT_B as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s0.bsize, subsize);
            finish_leaf_out(out, s0, leaves, output_enabled);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s1,
                mi_row,
                mi_col + hbs,
                PARTITION_VERT_B as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s1.bsize, bsize2);
            finish_leaf_out(out, s1, leaves, output_enabled);
            let out = encode_b_intra_dry(
                env,
                state,
                recon_y,
                recon_u,
                recon_v,
                cfl,
                s2,
                mi_row + hbs,
                mi_col + hbs,
                PARTITION_VERT_B as usize,
                output_enabled,
                true,
            );
            debug_assert_eq!(s2.bsize, bsize2);
            finish_leaf_out(out, s2, leaves, output_enabled);
        }
        // Off-frame placeholder — unreachable past the entry frame-bound guard.
        SbTree::Absent => {}
    }
    update_ext_partition_context(
        &mut state.above_pctx,
        &mut state.left_pctx,
        mi_row,
        mi_col,
        subsize,
        bsize,
        partition,
    );
}

// ===========================================================================
// IntraBC COEFF arm re-encode — `av1_encode_sb`'s inter path (encodemb.c:636)
// over `encode_block_inter` (:482).
//
// Plane-outer (Y, U, V), each plane mu-64 chunked, and within a chunk a raster
// over `max_tx_size` units. LUMA recurses on `mbmi->inter_tx_size` until
// `tx_size == plane_tx_size`; CHROMA is UNIFORM (`av1_get_max_uv_txsize`) and
// takes `encode_block` directly (:505 `if (tx_size == plane_tx_size || plane)`).
// ===========================================================================

/// Shared per-txb state for the intrabc coeff-arm re-encode.
struct IbcTxbCtx<'a> {
    pixels_to_frame_edge: Option<(usize, usize)>,
    plane: usize,
    plane_bsize: usize,
    tx_size_uniform_uv: usize,
    bd: u8,
    lossless: bool,
    stride: usize,
    ref_off: usize,
    src: &'a [u16],
    src_off: usize,
    rows: &'a aom_dsp::quant::PlaneQuantRows<'a>,
    coeff_costs: &'a CoeffCostSet,
    rdmult: i32,
    sharpness: i32,
    iq_tuning: bool,
    use_chroma_trellis_rd_mult: bool,
    qm_level: Option<usize>,
    use_trellis: bool,
    max_blocks_wide: usize,
    max_blocks_high: usize,
}

/// One txb of the coeff-arm re-encode: transform + quantize (+ trellis),
/// reconstruct into `recon`, and stamp the local entropy context.
/// Mirrors `encode_block` (encodemb.c:390) on the inter path — no intra
/// prediction (the DV copy already wrote `recon`), and the residual is taken
/// against the CURRENT recon contents (the prediction).
#[allow(clippy::too_many_arguments)]
fn ibc_encode_txb(
    c: &IbcTxbCtx,
    recon: &mut [u16],
    ta: &mut [i8],
    tl: &mut [i8],
    blk_row: usize,
    blk_col: usize,
    tx_size: usize,
    tx_type: usize,
) -> TxbEncode {
    let (txw, txh) = (TXS_W[tx_size], TXS_H[tx_size]);
    let (txw_u, txh_u) = (txw >> 2, txh >> 2);
    let txb_off = c.ref_off + (blk_row * c.stride + blk_col) * 4;
    let src_txb_off = c.src_off + (blk_row * c.stride + blk_col) * 4;

    // The prediction currently occupying the recon plane at this txb.
    let mut pred = vec![0u16; txw * txh];
    for r in 0..txh {
        pred[r * txw..r * txw + txw]
            .copy_from_slice(&recon[txb_off + r * c.stride..txb_off + r * c.stride + txw]);
    }
    // av1_subtract_txb.
    let mut residual = vec![0i16; txw * txh];
    for r in 0..txh {
        for col in 0..txw {
            residual[r * txw + col] = (i32::from(c.src[src_txb_off + r * c.stride + col])
                - i32::from(pred[r * txw + col])) as i16;
        }
    }

    if let Some((w, h)) = c.pixels_to_frame_edge {
        let vw = txw.min(w.saturating_sub(blk_col * 4));
        let vh = txh.min(h.saturating_sub(blk_row * 4));
        if vw < txw || vh < txh {
            crate::border_pad::fill_residue_outside_frame(
                &mut residual,
                txw,
                txw,
                txh,
                vw,
                vh,
                tx_type,
            );
        }
    }

    let kind = if c.use_trellis {
        crate::QuantKind::Fp
    } else {
        crate::QuantKind::B
    };
    let mut qp = crate::QuantParams::from_plane_rows(c.rows, kind, c.bd, c.lossless);
    if let Some(level) = c.qm_level {
        qp = qp.with_qm(level, 0);
    }
    let tables = c.coeff_costs.tables(tx_size);
    let (qcoeff, dqcoeff, eob, ent_ctx, txb_skip_ctx, dc_sign_ctx);
    if c.use_trellis {
        let bctx = crate::BlockContext {
            above: &ta[blk_col..],
            left: &tl[blk_row..],
            plane: c.plane,
            plane_bsize: c.plane_bsize,
        };
        let opt = crate::OptimizeInputs {
            cost: &tables,
            rdmult: if c.plane > 0 {
                crate::var_tx::trellis_rdmult_inter_uv(
                    c.rdmult,
                    c.sharpness,
                    c.bd,
                    c.iq_tuning,
                    c.use_chroma_trellis_rd_mult,
                )
            } else {
                crate::var_tx::trellis_rdmult_inter_y(c.rdmult, c.sharpness, c.bd, c.iq_tuning)
            },
            sharpness: c.sharpness,
        };
        let r = crate::xform_quant_optimize(&residual, tx_size, tx_type, kind, &qp, &bctx, &opt);
        qcoeff = r.qcoeff;
        dqcoeff = r.dqcoeff;
        eob = r.eob;
        ent_ctx = r.txb_entropy_ctx;
        txb_skip_ctx = r.txb_skip_ctx;
        dc_sign_ctx = r.dc_sign_ctx;
    } else {
        let r = crate::xform_quant(&residual, tx_size, tx_type, kind, &qp, false);
        qcoeff = r.qcoeff;
        dqcoeff = r.dqcoeff;
        eob = r.eob;
        ent_ctx = r.txb_entropy_ctx;
        let (sc, dc) = get_txb_ctx(
            c.plane_bsize,
            tx_size,
            c.plane,
            &ta[blk_col..],
            &tl[blk_row..],
        );
        txb_skip_ctx = sc as usize;
        dc_sign_ctx = dc as usize;
    }

    // if (*eob) av1_inverse_transform_block -> recon.
    if eob > 0 {
        let mut tight = pred.clone();
        aom_dsp::transform::inv_txfm2d::av1_inverse_transform_add(
            &dqcoeff,
            &mut tight,
            txw,
            tx_type,
            tx_size,
            i32::from(c.bd),
            eob as usize,
            c.lossless,
        );
        for r in 0..txh {
            recon[txb_off + r * c.stride..txb_off + r * c.stride + txw]
                .copy_from_slice(&tight[r * txw..r * txw + txw]);
        }
    }

    // av1_set_txb_context (full txb footprint).
    let a_end = (blk_col + txw_u).min(ta.len());
    let l_end = (blk_row + txh_u).min(tl.len());
    for a in ta[blk_col..a_end].iter_mut() {
        *a = ent_ctx as i8;
    }
    for l in tl[blk_row..l_end].iter_mut() {
        *l = ent_ctx as i8;
    }
    let _ = (c.tx_size_uniform_uv, c.max_blocks_wide, c.max_blocks_high);

    TxbEncode {
        tx_type,
        eob,
        txb_entropy_ctx: ent_ctx,
        // KB-PERF-49: `TxbEncode`'s coefficient pair is inline-64 now; this
        // intrabc path still produces owned `Vec`s, so it copies in.
        coeffs: crate::encode_intra::coeff_pair(&qcoeff, &dqcoeff),
        txb_skip_ctx,
        dc_sign_ctx,
    }
}

/// `encode_block_inter` (encodemb.c:482) LUMA recursion: descend until
/// `tx_size == inter_tx_size[get_txb_size_index(bsize, blk_row, blk_col)]`,
/// then encode that leaf. Appends txbs in C's depth-first order.
#[allow(clippy::too_many_arguments)]
fn ibc_encode_block_inter_y(
    c: &IbcTxbCtx,
    recon: &mut [u16],
    ta: &mut [i8],
    tl: &mut [i8],
    pers_a: &mut [i8],
    pers_l: &mut [i8],
    out: &mut TxbsVec,
    tx_type_map: &mut [u8],
    map_stride: usize,
    inter_tx_size: &[usize; 16],
    blk_row: usize,
    blk_col: usize,
    tx_size: usize,
) {
    if blk_row >= c.max_blocks_high || blk_col >= c.max_blocks_wide {
        return;
    }
    let idx = crate::var_tx::get_txb_size_index(c.plane_bsize, blk_row, blk_col);
    let plane_tx_size = inter_tx_size[idx];
    if tx_size == plane_tx_size {
        // av1_get_tx_type(PLANE_TYPE_Y): the map entry at this txb origin.
        // av1_get_tx_type(PLANE_TYPE_Y) — DCT_DCT at lossless / sqr_up > TX_32X32,
        // else the map entry at this txb origin.
        let tx_type = crate::encode_intra::get_tx_type_y(
            c.lossless,
            tx_size,
            tx_type_map,
            map_stride,
            blk_row,
            blk_col,
        );
        // C's tokenize (`av1_update_and_record_txb_context`) derives the
        // WRITE-side (txb_skip_ctx, dc_sign_ctx) from the PERSISTENT arrays,
        // read BEFORE this txb's own (edge-clipped) stamp — KB-6's write-ctx
        // root. The local ta/tl (full-footprint) feed only the trellis.
        let (tok_tsc, tok_dsc) = get_txb_ctx(
            c.plane_bsize,
            tx_size,
            c.plane,
            &pers_a[blk_col..],
            &pers_l[blk_row..],
        );
        let mut txb = ibc_encode_txb(c, recon, ta, tl, blk_row, blk_col, tx_size, tx_type);
        txb.txb_skip_ctx = tok_tsc as usize;
        txb.dc_sign_ctx = if txb.qcoeff().first().copied().unwrap_or(0) != 0 {
            tok_dsc as usize
        } else {
            0
        };
        // av1_set_entropy_contexts (blockd.c:29): full footprint inside the
        // visible area, ZERO beyond it.
        ibc_stamp_persistent(
            pers_a,
            pers_l,
            blk_row,
            blk_col,
            tx_size,
            txb.txb_entropy_ctx as i8,
            c.max_blocks_wide,
            c.max_blocks_high,
        );
        // `if (*eob == 0 && plane == 0) update_txk_array(.., DCT_DCT)`.
        if txb.eob == 0 {
            crate::encode_intra::update_txk_array(
                tx_type_map,
                map_stride,
                blk_row,
                blk_col,
                tx_size,
                0,
            );
        }
        out.push(txb);
        return;
    }
    let sub_txs = crate::var_tx::SUB_TX_SIZE_MAP[tx_size];
    let bsw = crate::var_tx::TX_SIZE_WIDE_UNIT[sub_txs];
    let bsh = crate::var_tx::TX_SIZE_HIGH_UNIT[sub_txs];
    let row_end = crate::var_tx::TX_SIZE_HIGH_UNIT[tx_size].min(c.max_blocks_high - blk_row);
    let col_end = crate::var_tx::TX_SIZE_WIDE_UNIT[tx_size].min(c.max_blocks_wide - blk_col);
    let mut row = 0usize;
    while row < row_end {
        let mut col = 0usize;
        while col < col_end {
            ibc_encode_block_inter_y(
                c,
                recon,
                ta,
                tl,
                pers_a,
                pers_l,
                out,
                tx_type_map,
                map_stride,
                inter_tx_size,
                blk_row + row,
                blk_col + col,
                sub_txs,
            );
            col += bsw;
        }
        row += bsh;
    }
}

/// `av1_set_entropy_contexts` (blockd.c:29) for ONE txb: stamp the cul across
/// the tx footprint, but ZERO the portion beyond the block's visible extent
/// (`memset(a + above_contexts, 0, txs_wide - above_contexts)`) — the
/// frame-edge tail-zero KB-6 pinned as a write-side probability defect.
#[allow(clippy::too_many_arguments)]
fn ibc_stamp_persistent(
    pers_a: &mut [i8],
    pers_l: &mut [i8],
    blk_row: usize,
    blk_col: usize,
    tx_size: usize,
    cul: i8,
    max_blocks_wide: usize,
    max_blocks_high: usize,
) {
    let txw_u = TXS_W[tx_size] >> 2;
    let txh_u = TXS_H[tx_size] >> 2;
    let above_contexts = txw_u.min(max_blocks_wide.saturating_sub(blk_col));
    let left_contexts = txh_u.min(max_blocks_high.saturating_sub(blk_row));
    for i in 0..txw_u {
        if blk_col + i < pers_a.len() {
            pers_a[blk_col + i] = if i < above_contexts { cul } else { 0 };
        }
    }
    for i in 0..txh_u {
        if blk_row + i < pers_l.len() {
            pers_l[blk_row + i] = if i < left_contexts { cul } else { 0 };
        }
    }
}

/// Encode inter and IntraBC transform blocks after the luma prediction has
/// been written to `recon_y`. The chroma prediction and each plane's residual
/// are processed in libaom's plane-outer, 64×64 chunk order.
#[allow(clippy::too_many_arguments)]
fn encode_b_inter_coeff(
    env: &SbEncodeEnv,
    state: &mut TileCtxState,
    recon_y: &mut [u16],
    recon_u: &mut [u16],
    recon_v: &mut [u16],
    winner: &mut LeafWinner,
    mi_row: i32,
    mi_col: i32,
    is_chroma_ref: bool,
    output_enabled: bool,
    obmc: Option<&crate::rdopt_obmc::ObmcPrediction>,
) -> LeafEncodeOut {
    let bsize = winner.bsize;
    let mi_w = MI_SIZE_WIDE_B[bsize];
    let mi_h = MI_SIZE_HIGH_B[bsize];
    let a0 = mi_col as usize;
    let l0 = (mi_row & 31) as usize;
    let ref_off_y = env.y_off(mi_row, mi_col);
    let use_trellis = crate::encode_intra::is_trellis_used(env.enable_optimize_b, output_enabled);
    // Frame-edge-clipped extents via the validated `max_block_wide/high` port
    // (av1_common_int.h:1567/1581) — hand-rolled mi-difference clips are wrong
    // for chroma and were the shape of the KB-6 edge defects.
    let (bwv, bhv, mb_to_right, mb_to_bottom) = crate::tx_search::max_block_units(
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

    // ---- plane 0 (Y): the var-tx quadtree ----
    debug_assert!(mi_w <= 32 && mi_h <= 32);
    let mut ta = [0i8; 32];
    let mut tl = [0i8; 32];
    let mut pers_a = [0i8; 32];
    let mut pers_l = [0i8; 32];
    crate::tx_search::copy_ctx(&mut ta, &state.above_ectx[0][a0..], mi_w);
    crate::tx_search::copy_ctx(&mut tl, &state.left_ectx[0][l0..], mi_h);
    crate::tx_search::copy_ctx(&mut pers_a, &state.above_ectx[0][a0..], mi_w);
    crate::tx_search::copy_ctx(&mut pers_l, &state.left_ectx[0][l0..], mi_h);
    let yc = IbcTxbCtx {
        pixels_to_frame_edge: env.pixels_to_frame_edge(mi_row, mi_col, false),
        plane: 0,
        plane_bsize: bsize,
        tx_size_uniform_uv: 0,
        bd: env.bd,
        lossless: env.lossless,
        stride: env.stride,
        ref_off: ref_off_y,
        src: env.src_y,
        src_off: ref_off_y,
        rows: env.rows_y,
        coeff_costs: env.coeff_costs_y,
        rdmult: env.rdmult,
        sharpness: env.sharpness,
        iq_tuning: env.tune.iq_tuning,
        use_chroma_trellis_rd_mult: !winner.is_inter || env.use_chroma_trellis_rd_mult,
        qm_level: env.qm_levels.map(|l| l[0]),
        use_trellis,
        max_blocks_wide: bwv,
        max_blocks_high: bhv,
    };
    // `get_vartx_max_txsize` (blockd.h:1452): at lossless the var-tx quadtree
    // root collapses to TX_4X4 — the re-encode walk, the pack txb walk and the
    // decoder's `decode_reconstruct_tx` all become a flat 4x4 raster (a
    // TX_16X8 root would emit the (0,0)(0,1)(1,0)(1,1)(0,2)… DFS order, which
    // every conforming decoder reads as plain raster at ONLY_4X4 — an arith
    // desync at the third txb onward, surfacing later as an invalid DV).
    let max_tx = if env.lossless {
        0 // TX_4X4
    } else {
        crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[bsize]
    };
    let bw_u = crate::var_tx::TX_SIZE_WIDE_UNIT[max_tx];
    let bh_u = crate::var_tx::TX_SIZE_HIGH_UNIT[max_tx];
    // KB-4 tx_type_map semantics: OUTPUT_ENABLED copies (the eob-0 -> DCT_DCT
    // resets land in a transient frame map, the winner keeps the search state);
    // DRY aliases (resets persist).
    let compound = crate::inter_rd::compound::Block::from_winner(winner);
    let mut frame_map;
    let map: &mut Vec<u8> = if output_enabled {
        frame_map = winner.tx_type_map.clone();
        &mut frame_map
    } else {
        &mut winner.tx_type_map
    };
    let mut y_txbs = TxbsVec::new();
    let mu_w = MI_SIZE_WIDE_B[12].min(mi_w); // BLOCK_64X64
    let mu_h = MI_SIZE_HIGH_B[12].min(mi_h);
    let mut idy = 0usize;
    while idy < mi_h {
        let mut idx = 0usize;
        while idx < mi_w {
            let unit_h = (idy + mu_h).min(mi_h);
            let unit_w = (idx + mu_w).min(mi_w);
            let mut blk_row = idy;
            while blk_row < unit_h {
                let mut blk_col = idx;
                while blk_col < unit_w {
                    ibc_encode_block_inter_y(
                        &yc,
                        recon_y,
                        &mut ta[..mi_w],
                        &mut tl[..mi_h],
                        &mut pers_a[..mi_w],
                        &mut pers_l[..mi_h],
                        &mut y_txbs,
                        map,
                        mi_w,
                        &winner.inter_tx_size,
                        blk_row,
                        blk_col,
                        max_tx,
                    );
                    blk_col += bw_u;
                }
                blk_row += bh_u;
            }
            idx += mu_w;
        }
        idy += mu_h;
    }
    state.above_ectx[0][a0..a0 + mi_w].copy_from_slice(&pers_a[..mi_w]);
    state.left_ectx[0][l0..l0 + mi_h].copy_from_slice(&pers_l[..mi_h]);

    // ---- planes 1/2 (U, V): DV prediction + the UNIFORM uv tx walk ----
    let mut u_out = None;
    let mut v_out = None;
    if !env.monochrome && is_chroma_ref {
        let ref_off_uv = env.uv_off(mi_row, mi_col, bsize);
        let plane_bsize = get_plane_block_size(bsize, env.ss_x, env.ss_y);
        let (pmw, pmh) = (MI_SIZE_WIDE_B[plane_bsize], MI_SIZE_HIGH_B[plane_bsize]);
        // The chroma plane block is padded to a 4x4 minimum, so for sub-8x8
        // luma this is LARGER than `bw >> ss_x` (see the RD-side note).
        let (cw, ch) = (
            crate::tx_search::BLK_W_B[plane_bsize],
            crate::tx_search::BLK_H_B[plane_bsize],
        );
        let uv_tx = av1_get_tx_size_uv(bsize, env.lossless, env.ss_x, env.ss_y);
        let au = (mi_col >> env.ss_x) as usize;
        let lu = ((mi_row & 31) >> env.ss_y) as usize;
        let (cvis_w, cvis_h, _, _) = crate::tx_search::max_block_units(
            env.mi_cols,
            env.mi_rows,
            mi_col,
            mi_row,
            mi_w as i32,
            mi_h as i32,
            crate::tx_search::BLK_W_B[plane_bsize],
            crate::tx_search::BLK_H_B[plane_bsize],
            env.ss_x,
            env.ss_y,
        );
        let txw_u = crate::var_tx::TX_SIZE_WIDE_UNIT[uv_tx];
        let txh_u = crate::var_tx::TX_SIZE_HIGH_UNIT[uv_tx];

        for (pi, (plane, recon)) in [(1usize, &mut *recon_u), (2usize, &mut *recon_v)]
            .into_iter()
            .enumerate()
        {
            let mut cpred = vec![0u16; cw * ch];
            if let Some(compound) = compound {
                compound.predict(env, (mi_row, mi_col), bsize, plane, &mut cpred);
            } else if winner.is_inter {
                let rf = env
                    .ref_frame
                    .and_then(|refs| refs[(winner.ref_frame0 - 1) as usize])
                    .expect("an inter leaf needs its prediction reference");
                let x = (((mi_col - (mi_col & env.ss_x as i32)) as usize) * 4) >> env.ss_x;
                let y = (((mi_row - (mi_row & env.ss_y as i32)) as usize) * 4) >> env.ss_y;
                crate::inter_pred_enc::predict_inter_chroma(
                    rf,
                    env.ref_frame,
                    plane,
                    (x, y),
                    (cw, ch),
                    (winner.mv_row, winner.mv_col),
                    (env.ss_x, env.ss_y),
                    winner.interp_filter,
                    env.bd,
                    winner.sub8x8_chroma_motion,
                    winner.motion_mode.warp.as_ref(),
                    &mut cpred,
                );
                if let Some(obmc) = obmc {
                    obmc.blend(plane, &mut cpred, cw);
                }
            } else {
                crate::intrabc_search::intrabc_predict_chroma(
                    recon,
                    ref_off_uv,
                    env.stride,
                    winner.dv_row,
                    winner.dv_col,
                    env.ss_x,
                    env.ss_y,
                    &mut cpred,
                    cw,
                    cw,
                    ch,
                    i32::from(env.bd),
                );
            }
            for r in 0..ch {
                recon[ref_off_uv + r * env.stride..ref_off_uv + r * env.stride + cw]
                    .copy_from_slice(&cpred[r * cw..r * cw + cw]);
            }

            debug_assert!(pmw <= 32 && pmh <= 32);
            let mut cta = [0i8; 32];
            let mut ctl = [0i8; 32];
            crate::tx_search::copy_ctx(&mut cta, &state.above_ectx[plane][au..], pmw);
            crate::tx_search::copy_ctx(&mut ctl, &state.left_ectx[plane][lu..], pmh);
            let mut cpers_a = cta;
            let mut cpers_l = ctl;
            let cc = IbcTxbCtx {
                pixels_to_frame_edge: env.pixels_to_frame_edge(mi_row, mi_col, true),
                plane,
                plane_bsize,
                tx_size_uniform_uv: uv_tx,
                bd: env.bd,
                lossless: env.lossless,
                stride: env.stride,
                ref_off: ref_off_uv,
                src: if plane == 1 { env.src_u } else { env.src_v },
                src_off: ref_off_uv,
                rows: if plane == 1 { env.rows_u } else { env.rows_v },
                coeff_costs: env.coeff_costs_uv,
                rdmult: env.rdmult,
                sharpness: env.sharpness,
                iq_tuning: env.tune.iq_tuning,
                use_chroma_trellis_rd_mult: env.use_chroma_trellis_rd_mult,
                qm_level: env.qm_levels.map(|l| l[plane]),
                use_trellis,
                max_blocks_wide: cvis_w,
                max_blocks_high: cvis_h,
            };
            let mut txbs = TxbsVec::new();
            let cmu_w = (MI_SIZE_WIDE_B[12] >> env.ss_x).min(pmw);
            let cmu_h = (MI_SIZE_HIGH_B[12] >> env.ss_y).min(pmh);
            let mut cidy = 0usize;
            while cidy < pmh {
                let mut cidx = 0usize;
                while cidx < pmw {
                    let uh = (cidy + cmu_h).min(pmh);
                    let uw = (cidx + cmu_w).min(pmw);
                    let mut br = cidy;
                    while br < uh {
                        let mut bc = cidx;
                        while bc < uw {
                            if br < cvis_h && bc < cvis_w {
                                // Chroma inherits the co-located LUMA tx type.
                                let tt = crate::var_tx::uv_tx_type_inter(
                                    uv_tx,
                                    env.lossless,
                                    env.reduced_tx_set_used,
                                    map,
                                    mi_w,
                                    br,
                                    bc,
                                    env.ss_x,
                                    env.ss_y,
                                );
                                let (tsc, dsc) = get_txb_ctx(
                                    plane_bsize,
                                    uv_tx,
                                    plane,
                                    &cpers_a[bc..pmw],
                                    &cpers_l[br..pmh],
                                );
                                let mut txb = ibc_encode_txb(
                                    &cc,
                                    recon,
                                    &mut cta[..pmw],
                                    &mut ctl[..pmh],
                                    br,
                                    bc,
                                    uv_tx,
                                    tt,
                                );
                                txb.txb_skip_ctx = tsc as usize;
                                txb.dc_sign_ctx = if txb.qcoeff().first().copied().unwrap_or(0) != 0
                                {
                                    dsc as usize
                                } else {
                                    0
                                };
                                ibc_stamp_persistent(
                                    &mut cpers_a[..pmw],
                                    &mut cpers_l[..pmh],
                                    br,
                                    bc,
                                    uv_tx,
                                    txb.txb_entropy_ctx as i8,
                                    cvis_w,
                                    cvis_h,
                                );
                                txbs.push(txb);
                            }
                            bc += txw_u;
                        }
                        br += txh_u;
                    }
                    cidx += cmu_w;
                }
                cidy += cmu_h;
            }
            state.above_ectx[plane][au..au + pmw].copy_from_slice(&cpers_a[..pmw]);
            state.left_ectx[plane][lu..lu + pmh].copy_from_slice(&cpers_l[..pmh]);
            let outcome = EncodeIntraPlaneOutcome {
                txbs,
                ta: cta,
                tl: ctl,
            };
            if pi == 0 {
                u_out = Some(outcome);
            } else {
                v_out = Some(outcome);
            }
        }
    }

    // av1_encode_sb (encodemb.c:648-660): for an INTER block `mbmi->skip_txfm`
    // is re-derived from the ENCODE-time coefficients — init 1, cleared by any
    // txb with eob > 0 (encode_block, :430). The search decided "no skip" on
    // its own quantization (its MSE gate may have skipped trellis); the encode
    // pass trellises every txb (`is_trellis_used`, FULL_TRELLIS_OPT), so a block
    // the search coded can land all-zero here — and C then codes it as skip=1:
    // no coeffs, entropy ctx 0 (av1_tokenize_sb_vartx → av1_reset_entropy_context),
    // `tx_size = tx_size_from_tx_mode(bsize)` and `set_txfm_ctxs(.., skip=1)`
    // (encode_superblock, partition_search.c:534-565, NOT dry-run gated). The
    // mutation lands on the winner the pack later writes (KB-41: 1080p cq57 s6
    // mi(18,78) — search skip=0 y_rate 193, encode all-zero → C skip=1).
    let all_zero = y_txbs.iter().all(|t| t.eob == 0)
        && u_out
            .as_ref()
            .is_none_or(|o| o.txbs.iter().all(|t| t.eob == 0))
        && v_out
            .as_ref()
            .is_none_or(|o| o.txbs.iter().all(|t| t.eob == 0));
    if all_zero {
        winner.skip_txfm = true;
        // tx_size_from_tx_mode(bsize, TX_MODE_SELECT) = max_txsize_rect_lookup
        // (TX_4X4 when lossless) — the decoder's read_tx_size skip arm.
        let tx = if env.lossless {
            0
        } else {
            crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[bsize]
        };
        winner.tx_size = tx;
        winner.inter_tx_size = [tx; 16];
        // set_txfm_ctxs(tx, w, h, skip && is_inter): ctx = block width/height
        // in pixels (the skip convention the skip arm already uses).
        state.above_tctx[a0..a0 + mi_w].fill((mi_w * 4) as u8);
        state.left_tctx[l0..l0 + mi_h].fill((mi_h * 4) as u8);
    } else {
        // txfm-partition contexts (the SEARCH-side arrays, which the SB rows
        // below read for their txfm_partition ctx): C stamps the var-tx leaf
        // sizes on BOTH runs — a DRY run via `tx_partition_set_contexts`
        // (partition_search.c:559-562) and the OUTPUT run via
        // `tx_partition_count_update` -> `update_txfm_count` ->
        // `txfm_partition_update` (partition_search.c:511-516, encodeframe
        // _utils.c). The pack keeps its OWN tctx (`write_tx_size_vartx`), so
        // skipping the output-run stamp here left the search arrays holding
        // the value restored at SB start — the row-ABOVE SB's stamp — and the
        // next SB row costed its tx split against ctx 18 where C had 19
        // (KB-41 root #19: 1080p cq57 s4, mi(32,90) under the IntraBC 8x8 at
        // mi(30,90) with leaf TX_4X4 eobs [0,0,5,0]).
        aom_dsp::entropy::partition::tx_partition_set_contexts(
            bsize,
            &winner.inter_tx_size,
            mb_to_right,
            mb_to_bottom,
            &mut state.above_tctx[a0..a0 + mi_w],
            &mut state.left_tctx[l0..l0 + mi_h],
        );
    }

    LeafEncodeOut {
        mi_row,
        mi_col,
        bsize,
        is_chroma_ref,
        store_y: false,
        y: EncodeIntraPlaneOutcome {
            txbs: y_txbs,
            ta,
            tl,
        },
        u: u_out,
        v: v_out,
    }
}

#[cfg(test)]
mod retained_leaf_tests {
    use super::*;
    use crate::encode_intra::{EncodeIntraPlaneOutcome, TxbEncode, TxbsVec, coeff_pair};

    fn txb(tx_type: usize, eob: u16, n: usize, seed: i32) -> TxbEncode {
        let q: Vec<i32> = (0..n as i32).map(|i| (i * 7 + seed) % 23 - 11).collect();
        let dq: Vec<i32> = q.iter().map(|v| v * 5).collect();
        TxbEncode {
            tx_type,
            eob,
            txb_entropy_ctx: (seed & 7) as u8,
            coeffs: if eob > 0 {
                coeff_pair(&q, &dq)
            } else {
                Default::default()
            },
            txb_skip_ctx: (seed & 3) as usize,
            dc_sign_ctx: (seed & 1) as usize,
        }
    }

    fn plane(txbs: Vec<TxbEncode>) -> EncodeIntraPlaneOutcome {
        let mut v = TxbsVec::new();
        v.extend(txbs);
        EncodeIntraPlaneOutcome {
            txbs: v,
            ta: [3; 32],
            tl: [4; 32],
        }
    }

    /// Everything the pack reads survives compaction; what it never reads
    /// (`dqcoeff`, `ta`/`tl`) comes back zeroed; eob-0 txbs keep no slab.
    #[test]
    fn compact_inflate_round_trips_the_pack_visible_fields() {
        let out = LeafEncodeOut {
            mi_row: 12,
            mi_col: 34,
            bsize: 9,
            is_chroma_ref: true,
            store_y: true,
            y: plane(vec![
                txb(3, 5, 16, 1),
                txb(0, 0, 16, 2),
                txb(9, 1024, 1024, 3),
            ]),
            u: Some(plane(vec![txb(1, 2, 16, 4)])),
            v: Some(plane(vec![txb(1, 0, 16, 5)])),
        };
        let c = RetainedLeaf::compact(&out);
        assert!(c.is_narrow(), "levels within i16 must be stored narrow");
        assert_eq!(c.heap_bytes(), 5 * 12 + (16 + 1024 + 16) * 2);
        assert_eq!(c.q.len(), 16 + 1024 + 16);
        let back = c.inflate();
        assert_eq!((back.mi_row, back.mi_col, back.bsize), (12, 34, 9));
        assert!(back.is_chroma_ref && back.store_y);
        let planes = [
            (&out.y, &back.y),
            (out.u.as_ref().unwrap(), back.u.as_ref().unwrap()),
            (out.v.as_ref().unwrap(), back.v.as_ref().unwrap()),
        ];
        for (a, b) in planes {
            assert_eq!(a.txbs.len(), b.txbs.len());
            for (x, y) in a.txbs.iter().zip(b.txbs.iter()) {
                assert_eq!(
                    (
                        x.tx_type,
                        x.eob,
                        x.txb_entropy_ctx,
                        x.txb_skip_ctx,
                        x.dc_sign_ctx
                    ),
                    (
                        y.tx_type,
                        y.eob,
                        y.txb_entropy_ctx,
                        y.txb_skip_ctx,
                        y.dc_sign_ctx
                    )
                );
                if x.eob > 0 {
                    assert_eq!(x.qcoeff(), y.qcoeff());
                    assert!(y.dqcoeff().iter().all(|&v| v == 0));
                } else {
                    assert!(y.qcoeff().is_empty());
                }
            }
            assert_eq!(b.ta, [0; 32]);
        }
        // Mono: no chroma planes come back.
        let mono = LeafEncodeOut {
            u: None,
            v: None,
            ..out.clone()
        };
        let m = RetainedLeaf::compact(&mono).inflate();
        assert!(m.u.is_none() && m.v.is_none());
        // inflate_into reuses a previously populated working form.
        let mut work = m;
        c.inflate_into(&mut work);
        assert_eq!(work, back);
        // A level outside i16 forces the wide slab, and still round-trips.
        let mut wide_out = out.clone();
        let big = coeff_pair(&[40_000, -70_000, 3, 0], &[0, 0, 0, 0]);
        wide_out.y.txbs[0] = TxbEncode {
            eob: 2,
            coeffs: big,
            ..txb(3, 2, 4, 1)
        };
        let cw = RetainedLeaf::compact(&wide_out);
        assert!(!cw.is_narrow());
        assert_eq!(cw.inflate().y.txbs[0].qcoeff(), &[40_000, -70_000, 3, 0]);
    }
}
