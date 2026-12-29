//! **Self-contained KEY-frame encode** — the outer shell that turns this port's
//! already byte-exact search / transform / entropy / pack layers into a complete
//! AV1 elementary stream, with **no C bootstrap anywhere in the path**.
//!
//! # What was missing before this module
//!
//! Every encoder path in this repo used to start by running real libaom and
//! parsing its output (`aom-bench`'s `port_encode(bootstrap: &[u8])`,
//! `aom-encode/tests/avif_parity.rs`): the sequence-header OBU was **copied
//! verbatim** from the C stream and the frame header's values were **read back**
//! out of C's `OBU_FRAME` with `read_uncompressed_header`. `write_sequence_
//! header_obu` (`aom_dsp::entropy::header`) was byte-exact but had **zero call
//! sites** in any `crates/*/src` — the writers existed, nothing fed them
//! (`docs/CONFIG_AXIS_INVENTORY_2026-07-30.md:477`, `coverage-audit/COVERAGE.md`
//! rows 1.3/1.4).
//!
//! [`encode_key_frame`] closes that: it derives the sequence header, the frame
//! header and the temporal-unit framing from a [`KeyFrameConfig`] plus the source
//! planes, and returns `TD OBU ++ sequence-header OBU ++ OBU_FRAME`.
//!
//! # What is derived here (nothing is replayed)
//!
//! | field | derivation |
//! |---|---|
//! | `seq_level_idx[op]` / `tier[op]` | [`crate::seq_level`] (`set_bitstream_level_tier`, `encoder.c:464`) |
//! | profile, bit depth, subsampling, monochrome | [`KeyFrameConfig`] (the `av1_cx_iface` profile rules, `dec_shim.c` mirror) |
//! | `num_bits_width/height`, `max_frame_*` | `init_seq_coding_tools` (`encoder.c:587`) |
//! | `still_picture` / `reduced_still_picture_hdr` | `init_seq_coding_tools`: a 1-frame encode with no `--full-still-picture-hdr` |
//! | `base_qindex` | [`crate::rc::base_qindex_from_cq`] (gated by `qindex_from_cq_diff`) |
//! | `allow_screen_content_tools` / `allow_intrabc` | [`crate::screen_detect`] (`av1_set_screen_content_options`, `encoder.c:2439`) |
//! | tile grid + per-tile mi bounds | `av1_get_tile_limits` + `av1_calculate_tile_cols/rows` + `av1_tile_set_row`/`_col`'s `AOMMIN` clamp (`tile_common.c`) |
//! | loop-filter levels | [`crate::lf_search::pick_filter_level`] on THIS port's own recon |
//! | `tx_mode` (SELECT vs LARGEST) | the `txb_split_count == 0` flip (`encodeframe.c:2797`), counted off this port's own winner trees |
//! | CDEF damping / bits / per-unit strengths | [`crate::pickcdef::av1_cdef_search`] on the port's own deblocked recon |
//! | loop-restoration frame types / unit size / per-RU params | `aom_dsp::restore::pick::pick_filter_restoration` on the port's own post-CDEF recon |
//! | tile payload | [`crate::pack::pack_tile`] + [`crate::pack::pack_tile_from_trees_lr`] |
//!
//! # Envelope (asserted, not assumed)
//!
//! [`encode_key_frame`] returns [`KeyFrameError`] rather than silently
//! mis-encoding whenever the config leaves the envelope this module is gated on:
//!
//! * ALL-INTRA usage, one KEY frame, `--end-usage=q`, `--cpu-used` 0..=9
//!   (values outside that range are refused);
//! * CDEF and loop restoration in ALL FOUR combinations. NOTE: real aomenc's
//!   ALLINTRA default is CDEF **off** with loop restoration **on** —
//!   `av1_cx_iface.c:3067` sets `enable_cdef = 0` for `AOM_USAGE_ALL_INTRA`
//!   ("CDEF has been found to blur images"). That default is byte-gated at
//!   every speed 0..=9, and `--enable-cdef=1` is byte-gated at speeds
//!   0..=9 too since 2026-09-12 (KB-56 — the FAST search levels were never
//!   assigned to `sf.cdef_pick_method`);
//! * superblock **64 or 128** ([`KeyFrameConfig::sb_size_128`] — 2026-09-03:
//!   the search/pack layers were already bsize-generic
//!   (`SbEncodeEnv::sb_size`, `rd_pick_partition_real`'s `bsize` param,
//!   `BLOCK_128X128` already used throughout `aom_dsp::entropy::partition`);
//!   the shell only had three hardcoded SB64 constants and the sequence
//!   header's `sb_size_128` bit. Byte-gated: multiple superblocks (up to
//!   3x3), a non-multiple-of-128 size (a partial edge superblock), CDEF+LR
//!   both on, bd10, speed 0 through 9, cq 0 and 63, and composed with an
//!   explicit multi-tile request), no superres, no QM, no film grain, no
//!   segmentation, no delta-q. **PALETTE AND INTRABC ARE ON by default since
//!   2026-09-10** ([`KeyFrameConfig::enable_palette`] /
//!   [`KeyFrameConfig::enable_intrabc`], matching aomenc's own ALLINTRA
//!   defaults and gated on the frame's screen decision exactly as C gates
//!   them, so they are inert on photographic content). They have their OWN
//!   byte gate against a MATCHED oracle —
//!   `screen_content_tools_byte_match_real_aomenc` drives
//!   `shim_encode_av1_kf_screen_content` with the same two knobs — because the
//!   427-cell gate's oracle (`shim_encode_av1_kf`) hardcodes
//!   `--enable-palette=0 --enable-intrabc=0` and is therefore blind to both by
//!   construction. IntraBC declines at coded-lossless, a bounded divergence
//!   documented at its site;
//! * **multi-tile** in the form `av1_get_tile_limits` MANDATES it (frames wider
//!   than `MAX_TILE_WIDTH` = 4096 px, or larger than `MAX_TILE_AREA`): each
//!   tile is packed independently with a fresh frame context — C's
//!   `write_modes` per-tile reset — and assembled through
//!   [`crate::obu_assemble::assemble_multitile_frame_obu_payload_derived`].
//!   Byte-gated at speeds 0..9 (KB-55 closed the VBP repack fold).
//!   **Explicit `--tile-columns` / `--tile-rows`**
//!   ([`KeyFrameConfig::tile_columns_log2`] / [`KeyFrameConfig::tile_rows_log2`],
//!   2026-09-03) are now exposed too — `derive_tile_info` already implemented
//!   C's `set_tile_info` clamp (`AOMMAX(tile_columns_cfg, min_log2_cols)`)
//!   correctly, it just always received `0, 0`. Byte-gated: forcing more
//!   tiles than the uniform-spacing default, requesting above a mandatory
//!   frame's minimum, and requesting BELOW a mandatory minimum (must clamp
//!   up — verified byte-identical to the same frame's un-requested cell).
//!
//! # Not yet wired (named, with the specific entry points)
//!
//! * ~~**`av1_determine_sc_tools_with_encoding`**~~ — resolved twice
//!   2026-09-13. For libaom parity it is **unreachable in this envelope**
//!   (KB-66: the only call site is `encode_with_recode_loop`, and one-pass +
//!   no lookahead forces `DISALLOW_RECODE`); the same machinery is **landed
//!   as the first `KeyFrameMode::Zenaom` deviation** (KB-67) — nominated on
//!   detector-negative frames by the margin gate / `screen_likelihood`
//!   hint, decided by C's own two-pass trial rule, never run under the
//!   `LibaomExact` default.
//!   Both formerly-pinned speed classes are CLOSED (2026-09-12): the
//!   speed >= 7 VBP class was the phase-2 repack's unconditional ALLINTRA
//!   rdmult-modifier fold (KB-55), and `--enable-cdef=1` at speed >= 4 was
//!   `sf.cdef_pick_method` never being set past LVL1 — the LVL3/LVL4/FROM_Q
//!   arms existed but were unreachable (KB-56).
//!
//! # Post-filter composition (CDEF + loop restoration together)
//!
//! Neither pack entry point covered a frame with CDEF AND restoration on:
//! `pack_tile_from_trees` carried only the CDEF strength literals and
//! `pack_tile_lr` only the interleaved per-RU restoration params. That
//! combination is reachable with `--enable-cdef=1 --enable-restoration=1`
//! (it is NOT the ALLINTRA default — see the envelope note above), so this
//! landing added
//! [`crate::pack::pack_tile_from_trees_lr`] (both, additive —
//! `pack_tile_from_trees` now delegates to it with `lr: None` and is
//! byte-unchanged) and follows C's `cdef_restoration_frame` order exactly:
//! deblock → `av1_cdef_search` → `av1_cdef_frame` (apply) →
//! `av1_pick_filter_restoration` on the POST-CDEF reconstruction. The LR
//! search sees both frames — `deblocked` and `cur` — because C saves boundary
//! lines from each (`av1_loop_restoration_save_boundary_lines` calls 0 and 1).

use aom_dsp::cdef::frame::{CdefFrameParams, cdef_frame_pulse};
use aom_dsp::entropy::enc::OdEcEnc;
use aom_dsp::entropy::header::{
    CdefHeader, ColorConfigParams, DecoderModelInfo, DeltaQParams, FilmGrainParams, FrameHeaderObu,
    FrameHeaderPrefix, FrameSizeHeader, LoopfilterHeader, QuantParamsHeader, RestorationHeader,
    SequenceHeaderObu, SequenceHeaderParams, TileInfoHeader, TimingInfoHeader,
    write_sequence_header_obu,
};
use aom_dsp::entropy::leb128::uleb_encode;
use aom_dsp::entropy::lr::{LrFrameConfig, RESTORE_NONE as LR_RESTORE_NONE};
use aom_dsp::entropy::obu::write_obu_header;
use aom_dsp::entropy::partition::KfFrameContext;
use aom_dsp::entropy::wb::WriteBitBuffer;
use aom_dsp::loopfilter::frame::{
    LfFrameBuf, LfMiGrid, LfParams, loop_filter_frame_opt_pulse, loop_filter_frame_u8_opt_pulse,
};
use aom_dsp::quant::av1_dc_quant_qtx;
use aom_dsp::quant::{Dequants, Quants, av1_build_quantizer, set_q_index};
use aom_dsp::restore::pick::{LrPlanePixels, LrSearchInput, pick_filter_restoration_pulse};
use aom_dsp::txb::cost_tokens_from_cdf;

use crate::encode_intra::TrellisOptType;
use crate::encode_sb::{LeafWinner, SbEncodeEnv, SbTree};
use crate::intra_uv_rd::UvLoopPolicy;
use crate::lf_search::{
    LfSearchFrame, LoopFilterLevels, pick_filter_level_from_q, pick_filter_level_mt_pulse,
};
use crate::obu_assemble::{
    OBU_FRAME, assemble_multitile_frame_obu_payload_derived, assemble_obu_frame_single_tile,
};
use crate::pack::{CdefPackState, LrPackParams, PackCfg, pack_tile_from_trees_lr_pulse};
use crate::partition_pick::PickFrameCfg;
use crate::pickcdef::CdefSearchFrame;
use crate::rd::{EncMode, FrameUpdateType, TuneMetric, av1_compute_rd_mult_based_on_qindex};
use crate::real_costs::RealCosts;
use crate::real_costs::derive_real_costs;
use crate::screen_detect::ScreenContentDecision;
use crate::speed_features::SpeedFeatures;
use crate::tx_search::{MI_SIZE_HIGH_B, MI_SIZE_WIDE_B};

/// `OBU_TEMPORAL_DELIMITER` (`av1/common/enums.h` `OBU_TYPE`).
pub const OBU_TEMPORAL_DELIMITER: u32 = 2;
/// `OBU_SEQUENCE_HEADER`.
pub const OBU_SEQUENCE_HEADER: u32 = 1;

/// `BLOCK_64X64` in the port's block-size enum.
const SB_BLOCK_64: usize = 12;
/// 64px / 4 — the mi units in one SB64 side.
const SB_MI_64: i32 = 16;
/// `BLOCK_128X128` in the port's block-size enum (`aom_dsp::entropy::partition`).
const SB_BLOCK_128: usize = 15;
/// 128px / 4 — the mi units in one SB128 side.
const SB_MI_128: i32 = 32;

/// `av1_set_default_ref_deltas` for a KEY frame (`loopfilter.c`) — the deltas a
/// frame with no primary ref starts from, and therefore the `last_*` the header
/// diffs against.
const KF_REF_DELTAS: [i8; 8] = [1, 0, 0, 0, -1, 0, -1, -1];
/// `av1_set_default_mode_deltas`.
const KF_MODE_DELTAS: [i8; 2] = [0, 0];

/// `PRIMARY_REF_NONE`.
const PRIMARY_REF_NONE: i32 = 7;

/// The CICP colour description and pixel range written into the sequence
/// header's `color_config` (AV1 5.5.2, `write_color_config`).
///
/// # Why this is configuration and not a constant
///
/// It used to be hardcoded — `(2, 2, 2)` "unspecified" with
/// `color_range = 0` (`AOM_CR_STUDIO_RANGE`) — which made two things
/// unreachable rather than unsupported:
///
/// * **full-range stills.** A caller with full-range samples had no way to say
///   so, and a consumer that converted for limited range would have discarded
///   ~13 % of the code range at 8 bits. zenavif's backend refuses
///   `EncodePixelRange::Full` by name today for exactly this reason.
/// * **AVIF alpha.** An alpha plane is an auxiliary *monochrome, full-range*
///   item; with the range pinned to studio the port could not signal one
///   correctly, so wiring the Cs400 item was blocked here rather than there.
///
/// [`Default`] reproduces the previous hardcode exactly, so every existing
/// gate is byte-identical (the writer emits `color_description_present_flag`
/// = 0 for the all-unspecified triple, and one `color_range` bit).
///
/// **This signals; it does not convert.** The encoder codes the samples it is
/// given — declaring `full_range` on limited-range samples mis-describes the
/// stream just as surely as the old hardcode did on full-range ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ColorDescription {
    /// CICP colour primaries (`AOM_CICP_CP_*`); 2 = unspecified.
    pub color_primaries: u32,
    /// CICP transfer characteristics (`AOM_CICP_TC_*`); 2 = unspecified.
    pub transfer_characteristics: u32,
    /// CICP matrix coefficients (`AOM_CICP_MC_*`); 2 = unspecified,
    /// 0 = identity (GBR), which AV1 allows only at 4:4:4.
    pub matrix_coefficients: u32,
    /// `AOM_CR_FULL_RANGE` when true, `AOM_CR_STUDIO_RANGE` when false.
    pub full_range: bool,
    /// AV1 4:2:0 chroma position. 0 is unknown, 1 is vertical and 2 is colocated.
    pub chroma_sample_position: u8,
}

impl Default for ColorDescription {
    fn default() -> Self {
        Self {
            color_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            full_range: false,
            chroma_sample_position: 0,
        }
    }
}

impl ColorDescription {
    /// The sRGB triple AV1 gives a special case: `color_primaries == BT_709`,
    /// `transfer == SRGB`, `matrix == IDENTITY`. The writer emits NO
    /// `color_range` bit for it, because the spec fixes the range to full and
    /// the subsampling to 4:4:4 (`write_color_config`, and
    /// `read_color_config`'s mirror at `header.rs:1978`).
    #[must_use]
    pub fn is_srgb(&self) -> bool {
        self.color_primaries == 1
            && self.transfer_characteristics == 13
            && self.matrix_coefficients == 0
    }
}

/// `AOME_SET_TUNING` — the tuning family. `Iq` / `Ssimulacra2` are the
/// still-image tunes; [`KeyFrameConfig::apply_tune`] installs their bundle
/// exactly as libaom's `handle_tuning` (av1_cx_iface.c:1938) does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Tune {
    /// `AOM_TUNE_PSNR` (0), the default.
    #[default]
    Psnr,
    /// `AOM_TUNE_IQ` (10).
    Iq,
    /// `AOM_TUNE_SSIMULACRA2` (11).
    Ssimulacra2,
}

impl Tune {
    /// The `aom_tune_metric` value (`AOME_SET_TUNING`).
    pub fn aomenc_value(self) -> i32 {
        match self {
            Tune::Psnr => 0,
            Tune::Iq => 10,
            Tune::Ssimulacra2 => 11,
        }
    }
    fn quant_tuning(self) -> aom_dsp::quant::QuantTuning {
        match self {
            Tune::Psnr => aom_dsp::quant::QuantTuning::Psnr,
            Tune::Iq => aom_dsp::quant::QuantTuning::Iq,
            Tune::Ssimulacra2 => aom_dsp::quant::QuantTuning::Ssimulacra2,
        }
    }
    fn metric(self) -> TuneMetric {
        match self {
            Tune::Psnr => TuneMetric::Psnr,
            Tune::Iq => TuneMetric::Iq,
            Tune::Ssimulacra2 => TuneMetric::Ssimulacra2,
        }
    }
}

/// `AV1E_SET_DELTAQ_MODE` on the ALLINTRA KEY path (the modes `setup_delta_q`,
/// encodeframe.c:316-356, reaches from a still encode).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DeltaQMode {
    /// `NO_DELTA_Q` (0).
    #[default]
    Off,
    /// `DELTA_Q_PERCEPTUAL` (2): per-superblock wavelet AC energy.
    Perceptual,
    /// `DELTA_Q_PERCEPTUAL_AI` (3): the wiener-variance map (`--deltaq-mode=3`).
    PerceptualAi,
    /// `DELTA_Q_VARIANCE_BOOST` (6): per-superblock source variance — the mode
    /// `tune=IQ` / `tune=SSIMULACRA2` install.
    VarianceBoost,
}

impl DeltaQMode {
    /// The `AV1E_SET_DELTAQ_MODE` value.
    pub fn aomenc_value(self) -> i32 {
        match self {
            DeltaQMode::Off => 0,
            DeltaQMode::Perceptual => 2,
            DeltaQMode::PerceptualAi => 3,
            DeltaQMode::VarianceBoost => 6,
        }
    }
}

/// `--disable-trellis-quant` (`AV1E_SET_DISABLE_TRELLIS_QUANT`, `init_rd_sf`
/// speed_features.c:2479-2498). aomenc's default is 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TrellisMode {
    /// 0: trellis in every pass.
    Full,
    /// 1: no trellis at all.
    Off,
    /// 2: trellis in the final (coding) pass only.
    FinalPass,
    /// 3 (default): full trellis, no estimate-yrd trellis (inter-only anyway).
    #[default]
    NoEstimateYrd,
}

impl TrellisMode {
    /// The `AV1E_SET_DISABLE_TRELLIS_QUANT` value.
    pub fn aomenc_value(self) -> i32 {
        match self {
            TrellisMode::Full => 0,
            TrellisMode::Off => 1,
            TrellisMode::FinalPass => 2,
            TrellisMode::NoEstimateYrd => 3,
        }
    }
    fn opt(self) -> TrellisOptType {
        match self {
            TrellisMode::Full => TrellisOptType::FullTrellisOpt,
            TrellisMode::Off => TrellisOptType::NoTrellisOpt,
            TrellisMode::FinalPass => TrellisOptType::FinalPassTrellisOpt,
            TrellisMode::NoEstimateYrd => TrellisOptType::NoEstimateYrdTrellisOpt,
        }
    }
}

/// The rate-distortion tuning knobs: everything libaom's `handle_tuning`
/// bundle touches, exposed individually so a caller can take the bundle
/// ([`KeyFrameConfig::apply_tune`]) or any piece of it. Every field is
/// byte-gated against real aomenc driven with the same explicit knobs
/// (`self_contained_tools.rs`). `Default` is aomenc's PSNR default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct QualityTools {
    /// `AOME_SET_TUNING`. Affects the rdmult weight (`av1_compute_rd_mult_based_on_qindex`),
    /// the trellis `rshift` arm, the chroma delta-q ramps and the QM level formula.
    pub tune: Tune,
    /// `--enable-qm=1` with `(qm_min, qm_max)` (`AV1E_SET_QM_MIN`/`_MAX`, 0..=15).
    /// `None` = QM off (aomenc's default; the tune bundle sets `Some((2, 10))`).
    pub qm: Option<(i32, i32)>,
    /// `--dist-metric=qm-psnr`: trellis and tx-search distortion weighted by the
    /// forward QM (`TuneKnobs::use_qm_dist_metric`). Installed by the tune bundle.
    pub qm_dist_metric: bool,
    /// `--sharpness` 0..=7 (`AOME_SET_SHARPNESS`): quantizer rounding bias,
    /// trellis `(8 - sharpness)` scaling, and the loop-filter `sharpness_level`.
    pub sharpness: i32,
    /// `--enable-adaptive-sharpness`: the qindex-adaptive loop-filter sharpness
    /// cap (picklpf.c:232-247). Installed by `tune=IQ` only.
    pub adaptive_sharpness: bool,
    /// `--enable-chroma-deltaq`: the frame chroma delta-q derivation
    /// (`av1_set_quantizer`, av1_quantize.c:886-966).
    pub chroma_deltaq: bool,
    /// `AV1E_SET_DELTAQ_MODE`. Inert at `cq_level == 0`.
    pub deltaq_mode: DeltaQMode,
    /// `--deltaq-strength` (percent, `AV1E_SET_DELTAQ_STRENGTH`), read only
    /// under [`DeltaQMode::VarianceBoost`]. aomenc's default is 100.
    pub deltaq_strength: u32,
    /// `--delta-lf-mode=1`: per-superblock loop-filter deltas riding on a
    /// firing delta-q mode (`enable_deltalf_mode = deltaq_mode != 0 &&
    /// deltalf_mode`, av1_cx_iface.c:1326). Inert when `deltaq_mode` is off.
    pub delta_lf: bool,
    /// `--enable-cdef=3` (`CDEF_ADAPTIVE`): with [`KeyFrameConfig::enable_cdef`],
    /// CDEF is off at `rc_cfg.cq_level <= 32`, strengths halved at `<= 220`, and
    /// low strengths zeroed at `base_qindex <= 140` (pickcdef.c:841-1091) — the
    /// first two thresholds compare the `quantizer_to_qindex`-MAPPED qindex
    /// (av1_cx_iface.c:1256), not the raw cq dial (KB-57). Installed by the tune
    /// bundle. Ignored when `enable_cdef` is false.
    pub cdef_adaptive: bool,
}

impl Default for QualityTools {
    fn default() -> Self {
        QualityTools {
            tune: Tune::Psnr,
            qm: None,
            qm_dist_metric: false,
            sharpness: 0,
            adaptive_sharpness: false,
            chroma_deltaq: false,
            deltaq_mode: DeltaQMode::Off,
            deltaq_strength: 100,
            delta_lf: false,
            cdef_adaptive: false,
        }
    }
}

/// The coding-tool toggles (PARITY.md families C8 partitions, C9 transforms,
/// C10 intra modes, C11 bitstream). Every field is an `aome_enc_control_id`
/// knob and `Default` is aomenc's default for it; all are byte-gated against
/// real aomenc driven with the same control (`self_contained_tools.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CodingTools {
    /// `AV1E_SET_ENABLE_RECT_PARTITIONS`.
    pub enable_rect_partitions: bool,
    /// `AV1E_SET_ENABLE_AB_PARTITIONS`.
    pub enable_ab_partitions: bool,
    /// `AV1E_SET_ENABLE_1TO4_PARTITIONS`.
    pub enable_1to4_partitions: bool,
    /// `AV1E_SET_MIN_PARTITION_SIZE` in pixels: 4, 8, 16, 32, 64 or 128.
    pub min_partition_size_px: u32,
    /// `AV1E_SET_MAX_PARTITION_SIZE` in pixels: 4, 8, 16, 32, 64 or 128.
    pub max_partition_size_px: u32,
    /// `AV1E_SET_ENABLE_INTRA_EDGE_FILTER` (a SEQUENCE-header bit).
    pub enable_intra_edge_filter: bool,
    /// `AV1E_SET_ENABLE_FILTER_INTRA` (a SEQUENCE-header bit).
    pub enable_filter_intra: bool,
    /// `AV1E_SET_ENABLE_SMOOTH_INTRA`.
    pub enable_smooth_intra: bool,
    /// `AV1E_SET_ENABLE_PAETH_INTRA`.
    pub enable_paeth_intra: bool,
    /// `AV1E_SET_ENABLE_CFL_INTRA`.
    pub enable_cfl_intra: bool,
    /// `AV1E_SET_ENABLE_DIRECTIONAL_INTRA`.
    pub enable_directional_intra: bool,
    /// `AV1E_SET_ENABLE_DIAGONAL_INTRA`.
    pub enable_diagonal_intra: bool,
    /// `AV1E_SET_ENABLE_ANGLE_DELTA`.
    pub enable_angle_delta: bool,
    /// `AV1E_SET_ENABLE_TX64`.
    pub enable_tx64: bool,
    /// `AV1E_SET_ENABLE_RECT_TX`.
    pub enable_rect_tx: bool,
    /// `AV1E_SET_ENABLE_FLIP_IDTX`.
    pub enable_flip_idtx: bool,
    /// `AV1E_SET_INTRA_DCT_ONLY`.
    pub use_intra_dct_only: bool,
    /// `AV1E_SET_INTRA_DEFAULT_TX_ONLY`.
    pub use_intra_default_tx_only: bool,
    /// `AV1E_SET_REDUCED_TX_TYPE_SET` (a FRAME-header bit).
    pub reduced_tx_type_set: bool,
    /// `AV1E_SET_ENABLE_TX_SIZE_SEARCH`. Off codes `TX_MODE_LARGEST`.
    pub enable_tx_size_search: bool,
    /// `AV1E_SET_CDF_UPDATE_MODE`: 0 codes `disable_cdf_update = 1`; 1 and 2
    /// both update on a lone KEY frame (mode 2's selective schedule is a
    /// multi-frame policy, encoder.c:4375).
    pub cdf_update_mode: u32,
    /// `AV1E_SET_DISABLE_TRELLIS_QUANT`.
    pub trellis: TrellisMode,
}

impl Default for CodingTools {
    fn default() -> Self {
        CodingTools {
            enable_rect_partitions: true,
            enable_ab_partitions: true,
            enable_1to4_partitions: true,
            min_partition_size_px: 4,
            max_partition_size_px: 128,
            enable_intra_edge_filter: true,
            enable_filter_intra: true,
            enable_smooth_intra: true,
            enable_paeth_intra: true,
            enable_cfl_intra: true,
            enable_directional_intra: true,
            enable_diagonal_intra: true,
            enable_angle_delta: true,
            enable_tx64: true,
            enable_rect_tx: true,
            enable_flip_idtx: true,
            use_intra_dct_only: false,
            use_intra_default_tx_only: false,
            reduced_tx_type_set: false,
            enable_tx_size_search: true,
            cdf_update_mode: 1,
            trellis: TrellisMode::NoEstimateYrd,
        }
    }
}

/// `dim_to_size` (partition_strategy.h:201): a square partition dimension in
/// pixels -> its `BLOCK_SIZE` index. Only called after validation admitted
/// the value.
fn dim_to_bsize(px: u32) -> usize {
    match px {
        4 => 0,
        8 => 3,
        16 => 6,
        32 => 9,
        64 => 12,
        _ => 15,
    }
}

/// Which behavioral contract [`encode_key_frame`] follows.
///
/// The default is the audited byte-parity contract; [`Self::Zenaom`] opts
/// into measured improvements libaom's own one-pass all-intra envelope
/// never reaches. Both modes emit spec-conformant AV1 — the difference is
/// whether the output is *byte-pinned* to libaom's one-pass stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeyFrameMode {
    /// Bit-exact against libaom's reachable one-pass all-intra behavior.
    /// Every byte-parity gate in this repo runs under this mode.
    #[default]
    LibaomExact,
    /// libaom's machinery plus measured, documented deviations. Today the
    /// only one is `av1_determine_sc_tools_with_encoding` — C's own
    /// two-pass screen-content trial (encoder_utils.c:1221), which C can
    /// only reach through the recode loop that one-pass/no-lookahead
    /// encoding disables (KB-66): on a detector-negative key frame, two
    /// cheap `FIXED_PARTITION`/`BLOCK_32X32` trial encodes at
    /// `q = max(q_orig, 244)` are compared by all-plane PSNR, and
    /// `allow_screen_content_tools` flips on when the tools-on pass wins
    /// C's v3.15 PSNR margin (`psnr_diff > 0.9 dB`, or
    /// `psnr_diff / palette_ratio > 4` with `palette_ratio >= 1e-4`, or
    /// `psnr_diff > 0.1 && palette_ratio >= 0.05 && psnr_diff / palette_ratio > 2`)
    /// **and** clears an empirical rate-compensated iso-rate guard using the
    /// trial passes' coded tile bytes
    /// (`psnr_diff - 6.0 * log2(bytes1 / bytes0) >= 0.05 dB`), preventing
    /// rate-inflating false flips on flat anti-aliased illustrations.
    ///
    /// To keep the common photographic path from paying for two trial
    /// encodes it almost never needs, the trial is NOMINATED only when the
    /// built-in detector's net score is positive (`count_palette * 16 >
    /// count_photo` — measured to cover every cell the trial can win) or
    /// the caller supplied a [`KeyFrameConfig::screen_likelihood`] hint at
    /// or above [`SCM_TRIAL_HINT_MIN`]. Everything the trial could change
    /// flows through the same `FeatureFlags` C flips, so a zenaom encode
    /// of detector-positive content is byte-identical to `LibaomExact`.
    Zenaom,
}

/// The `screen_likelihood` hint value at or above which a zenaom encode
/// nominates the screen-content trial on a detector-negative frame. Set
/// recall-oriented rather than decision-oriented: the trial itself is the
/// measured decider, so the hint only bounds how often the ~2 extra
/// fixed-partition encodes run. `0.10` sits above zenanalyze
/// `patch_fraction`'s photo p90 (0.037) and far below its screen p50
/// (0.726) — obvious photos never pay for the trial.
pub const SCM_TRIAL_HINT_MIN: f32 = 0.10;

/// The built-in nomination margin for the zenaom SCM trial: run the trial
/// when the screen detector's raw score — `(count_palette - count_photo/16)
/// * 2560`, positive past `area` — is merely POSITIVE (`count_palette * 16 >
///   count_photo`). Measured on the `zenaom_scm_trial` probe matrix: C's own
/// trial wins on cells scoring as low as 3.9% of the positive threshold
/// (256x256, 64x64 UI patch: `psnr_diff/palette_ratio = 6.0 > 4`), so any
/// fractional-threshold gate misses real flips; pure photographic noise
/// scores deep negative (every block lands in `count_photo`), and the
/// remaining false-positive class — flat-but-legible content like clear
/// sky — is exactly what palette codes well anyway. Detector-positive
/// content skips the trial entirely (C's own guard).
/// Everything [`encode_key_frame`] needs that is not the pixels.
///
/// The field set is deliberately the CLI-equivalent one
/// `aom-sys-ref`'s `shim_encode_av1_kf` drives, so a byte diff against real
/// aomenc is a like-for-like comparison.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct KeyFrameConfig {
    /// `cfg.g_w` — the true crop width in luma pixels.
    pub width: usize,
    /// `cfg.g_h`.
    pub height: usize,
    /// `cfg.g_bit_depth` / `g_input_bit_depth`: 8, 10 or 12.
    pub bit_depth: u8,
    /// `cfg.monochrome`.
    pub monochrome: bool,
    /// Chroma subsampling. Monochrome carries `(1, 1)` (the `AOM_IMG_FMT_I420`
    /// the shim allocates for a mono image), matching every harness in this
    /// repo.
    pub ss_x: usize,
    /// See [`Self::ss_x`].
    pub ss_y: usize,
    /// `AOME_SET_CQ_LEVEL` — the 0..=63 quantizer level, mapped to
    /// `base_qindex` by [`crate::rc::base_qindex_from_cq`].
    pub cq_level: i32,
    /// `AOME_SET_CPUUSED` — 0..=9. Byte-parity with real aomenc holds across
    /// the whole range with CDEF off (the ALLINTRA default); see the module
    /// docs for the two pinned regions (`--enable-cdef=1` at >= 4, and >= 7
    /// above roughly 3x3 superblocks).
    pub cpu_used: i32,
    /// `aom_codec_enc_config_default`'s usage: 2 = `AOM_USAGE_ALL_INTRA`,
    /// 0 = `AOM_USAGE_GOOD_QUALITY`.
    pub usage: u32,
    /// `AV1E_SET_ENABLE_CDEF`. Real aomenc's ALLINTRA default is **0**
    /// (`av1_cx_iface.c:3067`).
    pub enable_cdef: bool,
    /// `AV1E_SET_ENABLE_RESTORATION`. Real aomenc's ALLINTRA default is **1**.
    /// Note the SEQUENCE-header bit is cleared at speed >= 5 regardless
    /// (`speed_features.c:2753`), which [`derive_sequence_header`] models.
    pub enable_restoration: bool,
    /// `AV1E_SET_TILE_COLUMNS` — the requested tile-column count is
    /// `2^tile_columns_log2` (`--tile-columns=N` on the aomenc CLI IS the
    /// log2 value already). `0` (the [`Self::allintra_speed0`] default)
    /// matches every existing gate: uniform spacing with no explicit
    /// request, so the MANDATORY minimum from `av1_get_tile_limits` /
    /// `set_tile_info` is what actually governs (see [`derive_tile_info`]).
    /// A request below that minimum is clamped up, exactly as C clamps it —
    /// this field cannot force FEWER tiles than a large frame requires.
    pub tile_columns_log2: i32,
    /// `AV1E_SET_TILE_ROWS`. See [`Self::tile_columns_log2`].
    pub tile_rows_log2: i32,
    /// Worker count for the phase-1 per-tile walk (`--threads`). Tiles are
    /// entropy-independent by construction, so the parallel frontier is the
    /// TILE ROW: workers get disjoint row bands of the source and recon
    /// planes via `split_at_mut` (no unsafe). `1` (the
    /// [`Self::allintra_speed0`] default) is the serial walk — byte-identical
    /// output either way, since the tile grid itself is unchanged. To
    /// parallelize, raise [`Self::tile_rows_log2`]: a 1-row grid has no
    /// parallel frontier. `0` is AUTO:
    /// [`std::thread::available_parallelism`], still clamped to the
    /// tile-row count, so it only parallelizes frames whose derived tile
    /// grid actually has rows. (C's row-mt threads the SB pipeline inside
    /// one tile; the port deliberately does not — it keeps C's own
    /// tile-independence property instead.)
    pub threads: usize,
    /// `AV1E_SET_SUPERBLOCK_SIZE` (`AOM_SUPERBLOCK_SIZE_128X128` when true,
    /// the `_64X64` default otherwise). `false` (the
    /// [`Self::allintra_speed0`] default) matches every other gate in this
    /// file.
    pub sb_size_128: bool,
    /// CICP colour description + pixel range. See [`ColorDescription`];
    /// [`Default`] reproduces the historical hardcode byte-for-byte.
    pub color: ColorDescription,
    /// `AV1E_SET_ENABLE_PALETTE` — real aomenc's default is **1**
    /// (`av1_cx_iface.c`'s `default_extra_cfg.enable_palette`), and the
    /// ALLINTRA override does not touch it.
    ///
    /// The knob only ENABLES the palette RD search; whether any block reaches
    /// it is still gated on the frame's `allow_screen_content_tools`, exactly
    /// as C gates it (`av1_allow_palette`, blockd.h:1503). So on photographic
    /// content this field is inert by construction — the screen detector
    /// decides.
    pub enable_palette: bool,
    /// `AV1E_SET_ENABLE_INTRABC` — real aomenc's default is **1**, and like
    /// [`Self::enable_palette`] it is gated on the screen decision
    /// (`rd_pick_intrabc_mode_sb`'s frame-wide bail, rdopt.c:3432-3434, which
    /// also drops the search at `rt_sf.use_nonrd_pick_mode`, i.e. speed >= 8).
    ///
    /// **Cost note, measured rather than assumed:** the IntraBC DV search is
    /// the port's most expensive stage on screen content (KB-41 records
    /// ~80 s per 1 MP at `--cpu-used 6`). A caller that wants screen-content
    /// compression without that latency can leave this `false` and keep
    /// [`Self::enable_palette`] — palette carries most of the win on UI
    /// content and costs far less.
    pub enable_intrabc: bool,
    /// The rate-distortion tuning knobs (tune, QM, sharpness, chroma delta-q,
    /// delta-q modes, adaptive CDEF). `Default` is aomenc's PSNR default;
    /// [`Self::apply_tune`] installs a tune's whole bundle.
    pub quality: QualityTools,
    /// The coding-tool toggles (partition / intra / transform / bitstream
    /// knobs). `Default` is aomenc's default for every one.
    pub tools: CodingTools,
    /// `--film-grain-table`: film-grain synthesis parameters to signal in the
    /// frame header (decode-side synthesis; the coded pixels are unchanged).
    /// The context fields (`monochrome`, `subsampling_*`, `is_inter_frame`) are
    /// overwritten from this configuration, as libaom derives them.
    #[cfg(feature = "__internals")]
    pub film_grain: Option<FilmGrainParams>,
    #[cfg(not(feature = "__internals"))]
    pub(crate) film_grain: Option<FilmGrainParams>,
    /// `--superres-mode=fixed --superres-denominator=N`: 0 = off, 9..=16 =
    /// code the frame at `width * 8 / N` luma columns and signal the upscale.
    /// Gated with CDEF and loop restoration OFF only (the post-filters run on
    /// the upscaled frame in libaom, which this path does not model yet) —
    /// a request that combines them is REFUSED by name.
    pub superres_denom: u8,
    /// The behavioral contract — see [`KeyFrameMode`]. [`KeyFrameMode::
    /// LibaomExact`] (the default) is the byte-parity mode every committed
    /// gate runs under; [`KeyFrameMode::Zenaom`] enables measured
    /// deviations, currently the screen-content trial encode.
    pub mode: KeyFrameMode,
    /// Advisory screen-content likelihood in `[0, 1]` for the
    /// [`KeyFrameMode::Zenaom`] trial gate — e.g. zenanalyze's
    /// `patch_fraction` or `screen_content_likelihood`, computed by the
    /// CALLER on the source image (the encoder only ever sees YUV planes,
    /// so a zenanalyze-grade signal has to come in from outside). A value
    /// at or above [`SCM_TRIAL_HINT_MIN`] nominates the trial on a
    /// detector-negative frame; `None` falls back to the built-in
    /// detector's own margin. Inert under [`KeyFrameMode::LibaomExact`].
    pub screen_likelihood: Option<f32>,
    #[cfg(feature = "zencodec")]
    pub(crate) decode_filter_override: Option<crate::params::DecodeFilterOverride>,
}

impl KeyFrameConfig {
    /// The `shim_encode_av1_kf` envelope with CDEF and loop restoration OFF:
    /// ALL-INTRA, `--cpu-used 0`. Set [`Self::enable_cdef`] /
    /// [`Self::enable_restoration`] for the other three post-filter
    /// combinations (all four are gated). Real aomenc's ALLINTRA default is
    /// CDEF **off** with restoration **on** (`av1_cx_iface.c:3067`).
    /// [`Self::cpu_used`] accepts 0..=9.
    pub fn allintra_speed0(
        width: usize,
        height: usize,
        bit_depth: u8,
        monochrome: bool,
        ss_x: usize,
        ss_y: usize,
        cq_level: i32,
    ) -> Self {
        Self {
            width,
            height,
            bit_depth,
            monochrome,
            ss_x,
            ss_y,
            cq_level,
            cpu_used: 0,
            usage: 2,
            enable_cdef: false,
            enable_restoration: false,
            tile_columns_log2: 0,
            tile_rows_log2: 0,
            threads: 1,
            sb_size_128: false,
            color: ColorDescription::default(),
            // aomenc's own ALLINTRA defaults. Both are gated on the frame's
            // screen-content decision, so they are inert on photographic
            // content and this is not a change to the photographic envelope.
            enable_palette: true,
            enable_intrabc: true,
            quality: QualityTools::default(),
            tools: CodingTools::default(),
            film_grain: None,
            superres_denom: 0,
            mode: KeyFrameMode::LibaomExact,
            screen_likelihood: None,
            #[cfg(feature = "zencodec")]
            decode_filter_override: None,
        }
    }

    /// Install a tune's whole bundle exactly as libaom's `handle_tuning`
    /// (av1_cx_iface.c:1938-1974) does when `AOME_SET_TUNING` is applied: QM on
    /// over levels 2..=10, sharpness 7, the QM-PSNR distortion metric, adaptive
    /// CDEF, chroma delta-q and Variance-Boost delta-q; `Iq` additionally turns
    /// adaptive sharpness on. `Psnr` only records the tune. Set the individual
    /// [`Self::quality`] fields AFTER this call to override pieces, as
    /// `aomenc --tune=iq --sharpness=3` would.
    pub fn apply_tune(&mut self, tune: Tune) {
        self.quality.tune = tune;
        if tune == Tune::Psnr {
            return;
        }
        // QM_FIRST_IQ_SSIMULACRA2 / QM_LAST_IQ_SSIMULACRA2 (quant_common.h:41-42).
        self.quality.qm = Some((2, 10));
        self.quality.sharpness = 7;
        self.quality.qm_dist_metric = true;
        self.enable_cdef = true;
        self.quality.cdef_adaptive = true;
        self.quality.chroma_deltaq = true;
        self.quality.deltaq_mode = DeltaQMode::VarianceBoost;
        // `screen_detection_mode = AOM_SCREEN_DETECTION_ANTIALIASING_AWARE` is
        // already the only detector this path runs.
        self.quality.adaptive_sharpness = tune == Tune::Iq;
    }

    /// The CODED luma width: `width` unless [`Self::superres_denom`] is set, in
    /// which case `av1_calculate_scaled_superres_size`'s
    /// `(width * SCALE_NUMERATOR + denom / 2) / denom`.
    pub fn coded_width(&self) -> usize {
        if self.superres_denom == 0 {
            self.width
        } else {
            crate::resize::coded_superres_width(self.width as i32, i32::from(self.superres_denom))
                as usize
        }
    }

    /// Check configuration support without allocating planes or encoding.
    ///
    /// The encoder calls this same validator. This reports configuration
    /// support, not a promise about source-buffer validity or allocation.
    pub fn validate_configuration(&self) -> Result<(), KeyFrameError> {
        if self.usage != 2 {
            return Err(KeyFrameError::Unsupported(
                "usage: only AOM_USAGE_ALL_INTRA (2) is gated",
            ));
        }
        self.validate_frame_parameters()
    }

    pub(crate) fn validate_frame_parameters(&self) -> Result<(), KeyFrameError> {
        let cfg = self;
        if !(0..=9).contains(&cfg.cpu_used) {
            return Err(KeyFrameError::Unsupported("cpu_used: must be 0..=9"));
        }
        if !matches!(cfg.bit_depth, 8 | 10 | 12) {
            return Err(KeyFrameError::Unsupported("bit_depth: must be 8, 10 or 12"));
        }
        if cfg.width == 0 || cfg.height == 0 {
            return Err(KeyFrameError::Unsupported("width/height: must be non-zero"));
        }
        if !(0..=63).contains(&cfg.cq_level) {
            return Err(KeyFrameError::Unsupported("cq_level: must be 0..=63"));
        }
        if cfg.monochrome && (cfg.ss_x, cfg.ss_y) != (1, 1) {
            return Err(KeyFrameError::Unsupported(
                "monochrome: ss must be (1, 1) (the AOM_IMG_FMT_I420 a mono image allocates)",
            ));
        }
        // AV1 has three chroma formats; (0, 1) is not one of them
        // (`aom_img_fmt_t`: I420 = (1,1), I422 = (1,0), I444 = (0,0)).
        if !matches!((cfg.ss_x, cfg.ss_y), (1, 1) | (1, 0) | (0, 0)) {
            return Err(KeyFrameError::Unsupported(
                "ss_x/ss_y: must be (1,1) 4:2:0, (1,0) 4:2:2 or (0,0) 4:4:4",
            ));
        }
        // The sequence header codes `frame_width_bits_minus_1` / `_height_` as
        // `f(4)` (AV1 5.5.1), so `num_bits_for_dim` must land in 1..=16 and the
        // largest representable dimension is 65536. Past that
        // `write_sequence_header` would emit `write_literal(16, 4)` == 0,
        // signalling ONE width bit and then writing seventeen — a silently
        // corrupt stream, not a refusal. `mi_dim`'s `as i32` is safe inside the
        // same bound.
        if cfg.width > MAX_FRAME_DIM || cfg.height > MAX_FRAME_DIM {
            return Err(KeyFrameError::Unsupported(
                "width/height: must be <= 65536 (frame_width_bits_minus_1 is f(4))",
            ));
        }
        // Colour description. The CICP fields are `f(8)` in `color_config`
        // (AV1 5.5.2), so anything past 255 would be silently truncated.
        if cfg.color.color_primaries > 255
            || cfg.color.transfer_characteristics > 255
            || cfg.color.matrix_coefficients > 255
        {
            return Err(KeyFrameError::Unsupported(
                "color: CICP code points are f(8) and must be <= 255",
            ));
        }
        if cfg.color.chroma_sample_position > 2
            || (cfg.color.chroma_sample_position != 0
                && (cfg.monochrome || (cfg.ss_x, cfg.ss_y) != (1, 1)))
        {
            return Err(KeyFrameError::Unsupported(
                "color: chroma sample position must be 0, 1 or 2 and applies only to 4:2:0",
            ));
        }
        // MC_IDENTITY means the three planes ARE G/B/R, so there is nothing to
        // subsample. AV1 makes this a conformance requirement, not a
        // preference: "if matrix_coefficients is equal to MC_IDENTITY,
        // subsampling_x is equal to 0 and subsampling_y is equal to 0"
        // (AV1 5.5.2), and libaom asserts it in `write_color_config`.
        if cfg.color.matrix_coefficients == 0 && (cfg.monochrome || (cfg.ss_x, cfg.ss_y) != (0, 0))
        {
            return Err(KeyFrameError::Unsupported(
                "color: matrix_coefficients = MC_IDENTITY requires 4:4:4 (ss (0,0)) and not monochrome",
            ));
        }
        // The sRGB triple takes `write_color_config`'s special branch, which
        // emits NO `color_range` bit at all — the spec fixes the range to FULL.
        // Accepting `full_range = false` here would code a stream every decoder
        // reads as full range while the caller was told it asked for studio:
        // exactly the silent mis-signalling this type exists to remove.
        if cfg.color.is_srgb() && !cfg.color.full_range {
            return Err(KeyFrameError::Unsupported(
                "color: the sRGB triple (BT.709 / sRGB / identity) is full-range by \
                 definition in AV1 — it codes no range bit; set full_range = true",
            ));
        }
        // Quality tools. Each bound is libaom's own `RANGE_CHECK` in
        // `validate_config` (av1_cx_iface.c) or the writer's field width.
        if let Some((lo, hi)) = cfg.quality.qm {
            if !(0..=15).contains(&lo) || !(0..=15).contains(&hi) || lo > hi {
                return Err(KeyFrameError::Unsupported(
                    "quality.qm: (qm_min, qm_max) must satisfy 0 <= qm_min <= qm_max <= 15",
                ));
            }
        }
        if !(0..=7).contains(&cfg.quality.sharpness) {
            return Err(KeyFrameError::Unsupported(
                "quality.sharpness: must be 0..=7",
            ));
        }
        if cfg.quality.deltaq_strength > 1000 {
            return Err(KeyFrameError::Unsupported(
                "quality.deltaq_strength: must be 0..=1000 (percent)",
            ));
        }
        // Coding tools.
        let square = |px: u32| matches!(px, 4 | 8 | 16 | 32 | 64 | 128);
        if !square(cfg.tools.min_partition_size_px)
            || !square(cfg.tools.max_partition_size_px)
            || cfg.tools.min_partition_size_px > cfg.tools.max_partition_size_px
        {
            return Err(KeyFrameError::Unsupported(
                "tools.min/max_partition_size_px: each must be 4, 8, 16, 32, 64 or 128, min <= max",
            ));
        }
        if cfg.tools.cdf_update_mode > 2 {
            return Err(KeyFrameError::Unsupported(
                "tools.cdf_update_mode: must be 0, 1 or 2",
            ));
        }
        // Film grain: the writer codes each field at a fixed width, so a value
        // outside its field would be silently truncated into a different stream.
        if let Some(g) = &cfg.film_grain {
            let pts_ok = |pts: &[[i32; 2]], n: i32, cap: i32| {
                (0..=cap).contains(&n)
                    && pts[..n.clamp(0, cap) as usize]
                        .iter()
                        .all(|p| (0..=255).contains(&p[0]) && (0..=255).contains(&p[1]))
            };
            if !(0..=65535).contains(&g.random_seed)
                || !pts_ok(&g.scaling_points_y, g.num_y_points, 14)
                || !pts_ok(&g.scaling_points_cb, g.num_cb_points, 10)
                || !pts_ok(&g.scaling_points_cr, g.num_cr_points, 10)
                || !(8..=11).contains(&g.scaling_shift)
                || !(0..=3).contains(&g.ar_coeff_lag)
                || !(6..=9).contains(&g.ar_coeff_shift)
                || !(0..=3).contains(&g.grain_scale_shift)
                || g.ar_coeffs_y
                    .iter()
                    .chain(&g.ar_coeffs_cb)
                    .chain(&g.ar_coeffs_cr)
                    .any(|&c| !(-128..=127).contains(&c))
                || [
                    g.cb_mult,
                    g.cb_luma_mult,
                    g.cb_offset,
                    g.cr_mult,
                    g.cr_luma_mult,
                    g.cr_offset,
                ]
                .iter()
                .any(|&v| !(0..=511).contains(&v))
            {
                return Err(KeyFrameError::Unsupported(
                    "film_grain: a parameter is outside its bitstream field (seed 16 bits, <= 14/10/10                      scaling points of 8-bit values, scaling_shift 8..=11, ar_coeff_lag 0..=3,                      ar_coeff_shift 6..=9, grain_scale_shift 0..=3, AR coeffs -128..=127, multipliers 0..=511)",
                ));
            }
        }
        // Superres.
        if cfg.superres_denom != 0 {
            if !(9..=16).contains(&cfg.superres_denom) {
                return Err(KeyFrameError::Unsupported(
                    "superres_denom: must be 0 (off) or 9..=16",
                ));
            }
            if cfg.enable_cdef || cfg.enable_restoration {
                return Err(KeyFrameError::Unsupported(
                    "superres_denom: gated with enable_cdef = false and enable_restoration = false                      only (libaom runs both post-filters on the UPSCALED frame under superres,                      which this path does not model yet)",
                ));
            }
            if cfg.width < 16 {
                return Err(KeyFrameError::Unsupported(
                    "superres_denom: the frame must be at least 16 luma columns wide",
                ));
            }
            // The tile grid of the CODED frame must be derivable too.
            cfg.derive_tiles_at(cfg.coded_width())?;
        }
        // Tiles. Derived, not taken on trust, and derived HERE so the query and
        // the encoder cannot disagree — `encode_key_frame` consumes the same
        // call's result rather than repeating the predicate.
        cfg.derive_tiles_at(cfg.width)?;
        Ok(())
    }

    /// The PADDED working geometry the encoder allocates its source and
    /// reconstruction planes at: `(stride, buf_h)` in luma samples.
    ///
    /// Not `width x height`. The planes are superblock-ALIGNED and
    /// border-extended, and the stride has a 320-sample floor, so a tall narrow
    /// frame pays far more per pixel than a square one — MEASURED: a
    /// 64x8320 encode peaks at **107.5 bytes per pixel** against 35.2 for
    /// 2048x2048, and the difference is entirely this padding (a 64-wide frame
    /// still buys a 320-sample stride). Any estimate keyed on `width * height`
    /// is wrong by 3x on that shape; this is what it must be keyed on.
    ///
    /// Shared with [`encode_key_frame`], which allocates from this exact
    /// derivation, so an estimate cannot drift from what is allocated.
    pub fn padded_plane_geometry(&self) -> (usize, usize) {
        let sb_mi = if self.sb_size_128 {
            SB_MI_128
        } else {
            SB_MI_64
        };
        let sb_px = (sb_mi * 4) as usize;
        let mi_cols = mi_dim(self.width as i32);
        let mi_rows = mi_dim(self.height as i32);
        let n_sb_x = ((mi_cols + sb_mi - 1) / sb_mi).max(1) as usize;
        let n_sb_y = ((mi_rows + sb_mi - 1) / sb_mi).max(1) as usize;
        let stride = 320.max(n_sb_x * sb_px + 4);
        let buf_h = (n_sb_y * sb_px + 4).max(self.height + 4);
        (stride, buf_h)
    }

    /// A side-effect-free UPPER BOUND on what an encode of this configuration
    /// will cost, for a caller deciding whether to attempt it.
    ///
    /// See [`EncodeEstimate`] for what the number is and is not.
    pub fn estimate(&self) -> EncodeEstimate {
        let (stride, buf_h) = self.padded_plane_geometry();
        let padded = (stride as u64).saturating_mul(buf_h as u64);
        let px = (self.width as u64).saturating_mul(self.height as u64);
        // Coded samples per pixel, doubled to stay integral: mono 2, 4:2:0 3,
        // 4:2:2 4, 4:4:4 6.
        let spp_x2: u64 = if self.monochrome {
            2
        } else {
            2 + 4 / (1u64 << (self.ss_x + self.ss_y).min(2))
        };
        let per_px = ESTIMATE_LEAF_BYTES_PER_PIXEL(self.cpu_used)
            .saturating_add(ESTIMATE_LEAF_BYTES_PER_SAMPLE_X2.saturating_mul(spp_x2) / 2);
        let workers = self.resolved_threads() as u64;
        EncodeEstimate {
            peak_memory_bytes: ESTIMATE_FIXED_BYTES
                .saturating_add(padded.saturating_mul(ESTIMATE_BYTES_PER_PADDED_SAMPLE))
                .saturating_add(px.saturating_mul(per_px))
                .saturating_add(
                    workers
                        .saturating_sub(1)
                        .saturating_mul(ESTIMATE_BYTES_PER_EXTRA_WORKER),
                ),
        }
    }

    /// The worker count an encode of this configuration will actually use:
    /// `threads`, or the host's available parallelism for `threads == 0`.
    pub fn resolved_threads(&self) -> usize {
        if self.threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            self.threads
        }
    }

    /// Check this configuration against caller-supplied [`EncodeLimits`].
    ///
    /// Separate from [`Self::validate_configuration`] because the two answer
    /// different questions: that one asks "can this encoder produce this
    /// stream at all", which is a property of the port, while this asks "does
    /// the CALLER allow it", which is a property of the request. A support
    /// query wants the first without the second; `encode_key_frame_with` runs
    /// both, in that order, before allocating anything.
    pub fn check_limits(&self, limits: &EncodeLimits) -> Result<(), KeyFrameError> {
        let px = (self.width as u64).saturating_mul(self.height as u64);
        if let Some(max) = limits.max_pixels {
            if px > max {
                return Err(KeyFrameError::LimitExceeded {
                    what: "pixels",
                    actual: px,
                    max,
                });
            }
        }
        if let Some(max) = limits.max_width {
            if self.width as u64 > max as u64 {
                return Err(KeyFrameError::LimitExceeded {
                    what: "width",
                    actual: self.width as u64,
                    max: max as u64,
                });
            }
        }
        if let Some(max) = limits.max_height {
            if self.height as u64 > max as u64 {
                return Err(KeyFrameError::LimitExceeded {
                    what: "height",
                    actual: self.height as u64,
                    max: max as u64,
                });
            }
        }
        if let Some(max) = limits.max_memory_bytes {
            let need = self.estimate().peak_memory_bytes;
            if need > max {
                return Err(KeyFrameError::LimitExceeded {
                    what: "memory_bytes",
                    actual: need,
                    max,
                });
            }
        }
        Ok(())
    }

    /// The uniform-spacing tile grid this configuration resolves to.
    ///
    /// **`rows * cols` is NOT `1 << (log2_cols + log2_rows)`, and assuming it
    /// was refused a configuration real aomenc accepts.** `av1_set_tile_info`
    /// clamps the REQUESTED log2 up to `min_log2_*` and down to `max_log2_*`
    /// (`tile_log2(1, sb_cols/sb_rows)`, i.e. the CEILING of the log2 of the
    /// superblock count), while `av1_calculate_tile_cols` / `_rows` derive the
    /// counts as loop counts over the superblocks. Whenever the superblock
    /// count on an axis is not a power of two and the request reaches the
    /// ceiling, the two disagree — measured at 200x136 SB64
    /// (`sb_cols = 4, sb_rows = 3`) with `--tile-columns=2 --tile-rows=2`:
    /// **`log2 = (2, 2)` but the grid is 4 x 3 = 12 tiles, not 16.** Real
    /// aomenc encodes that happily, and the AV1 uniform-spacing decoder derives
    /// the same 12 by running the same loop, so the stream is well formed; the
    /// log2 pair is a FIELD WIDTH (`context_update_tile_id`) and the product is
    /// the tile COUNT, and they are simply different quantities.
    ///
    /// Shared by [`Self::validate_configuration`] (which discards the value)
    /// and [`encode_key_frame`] (which uses it), so the support query and the
    /// encoder cannot disagree about which grids are accepted.
    #[cfg(feature = "__internals")]
    pub fn derive_tiles(&self) -> Result<TileInfoHeader, KeyFrameError> {
        self.derive_tiles_at(self.coded_width())
    }

    #[cfg(not(feature = "__internals"))]
    #[allow(dead_code)]
    pub(crate) fn derive_tiles(&self) -> Result<TileInfoHeader, KeyFrameError> {
        self.derive_tiles_at(self.coded_width())
    }

    /// [`Self::derive_tiles`] at an explicit CODED width (superres codes fewer
    /// luma columns than `width`, and the tile grid follows the coded frame).
    fn derive_tiles_at(&self, coded_width: usize) -> Result<TileInfoHeader, KeyFrameError> {
        let mib_size_log2 = if self.sb_size_128 { 5u32 } else { 4u32 }; // SB128 / SB64
        let tile_info = derive_tile_info(
            mi_dim(coded_width as i32),
            mi_dim(self.height as i32),
            mib_size_log2,
            self.tile_columns_log2,
            self.tile_rows_log2,
        );
        debug_assert!(
            tile_info.rows >= 1
                && tile_info.cols >= 1
                && tile_info.rows <= 1usize << tile_info.log2_rows
                && tile_info.cols <= 1usize << tile_info.log2_cols,
            "a uniform-spacing axis holds at most `1 << log2` tiles and at \
             least one: got {} x {} against log2 ({}, {})",
            tile_info.cols,
            tile_info.rows,
            tile_info.log2_cols,
            tile_info.log2_rows
        );
        Ok(tile_info)
    }

    /// `cfg.g_profile` exactly as `encode_av1_kf_impl` (`dec_shim.c:508-518`)
    /// derives it from bit depth + subsampling, which is itself the
    /// `av1_cx_iface` rule: 4:4:4 at 8/10-bit is PROFILE_1, 12-bit and 4:2:2
    /// are PROFILE_2, everything else PROFILE_0.
    pub fn profile(&self) -> i32 {
        let is_444 = self.ss_x == 0 && self.ss_y == 0;
        let mut profile = if self.bit_depth == 12 {
            2
        } else if is_444 {
            1
        } else {
            0
        };
        if !self.monochrome && self.ss_x == 1 && self.ss_y == 0 {
            profile = 2; // 4:2:2
        }
        profile
    }

    /// `mono ? 1 : 3`.
    pub fn num_planes(&self) -> usize {
        if self.monochrome { 1 } else { 3 }
    }

    /// The chroma plane dimensions (`(0, 0)` when monochrome).
    pub fn chroma_dims(&self) -> (usize, usize) {
        if self.monochrome {
            (0, 0)
        } else {
            (
                (self.width + self.ss_x) >> self.ss_x,
                (self.height + self.ss_y) >> self.ss_y,
            )
        }
    }
}

/// Borrowed Y, U and V planes containing right-aligned u16 codes.
///
/// [`Self::new`] expects tight rows. Use [`Self::with_strides`] for padded or
/// cropped rows. The encoder reads only active samples and validates their
/// range against the configured bit depth.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct KeyFramePlanes<'a> {
    /// Luma.
    pub y: &'a [u16],
    /// Cb (empty when monochrome).
    pub u: &'a [u16],
    /// Cr (empty when monochrome).
    pub v: &'a [u16],
    strides: Option<[usize; 3]>,
}

impl<'a> KeyFramePlanes<'a> {
    /// Tightly packed `y`/`u`/`v` slices; pass `&[]` for `u` and `v` on a
    /// monochrome encode.
    pub const fn new(y: &'a [u16], u: &'a [u16], v: &'a [u16]) -> Self {
        KeyFramePlanes {
            y,
            u,
            v,
            strides: None,
        }
    }

    /// Borrow planes with independent row strides in samples, ordered Y, U, V.
    /// Each slice must cover its last active sample. Chroma is empty for monochrome.
    pub const fn with_strides(mut self, strides: [usize; 3]) -> Self {
        self.strides = Some(strides);
        self
    }

    /// Independent row strides in samples (`[y, u, v]`), if set via [`Self::with_strides`].
    pub const fn strides(&self) -> Option<[usize; 3]> {
        self.strides
    }

    pub(crate) const fn has_strides(self) -> bool {
        self.strides.is_some()
    }

    pub(crate) fn layout(self, cfg: &KeyFrameConfig) -> [(&'a [u16], usize, usize, usize); 3] {
        let (cw, ch) = cfg.chroma_dims();
        let [sy, su, sv] = self.strides.unwrap_or([cfg.width, cw, cw]);
        [
            (self.y, cfg.width, cfg.height, sy),
            (self.u, cw, ch, su),
            (self.v, cw, ch, sv),
        ]
    }

    pub(crate) fn packed(
        self,
        cfg: &KeyFrameConfig,
        opts: &EncodeConfig<'_>,
        native_memory: u64,
    ) -> Result<PackedPlanes<'a>, KeyFrameError> {
        let layout = self.layout(cfg);
        let scratch = layout
            .iter()
            .take(cfg.num_planes())
            .filter(|(_, w, _, stride)| w != stride)
            .map(|(_, w, h, _)| 2 * *w as u64 * *h as u64)
            .sum::<u64>();
        opts.check_memory(native_memory.saturating_add(scratch))?;
        let mut packed = layout.map(|(data, _, _, _)| std::borrow::Cow::Borrowed(data));
        for ((data, w, h, stride), plane) in
            layout.into_iter().zip(&mut packed).take(cfg.num_planes())
        {
            if w == 0 || stride == w {
                continue;
            }
            *plane = std::borrow::Cow::Owned(copy_plane((data, w, h, stride), opts)?);
        }
        Ok(PackedPlanes(packed))
    }
}

pub(crate) fn copy_plane(
    (data, width, height, stride): (&[u16], usize, usize, usize),
    opts: &EncodeConfig<'_>,
) -> Result<Vec<u16>, KeyFrameError> {
    let mut samples = reserve_samples(width, height)?;
    for row in 0..height {
        opts.check_stop()?;
        samples.extend_from_slice(&data[row * stride..row * stride + width]);
    }
    Ok(samples)
}

pub(crate) struct PackedPlanes<'a>([std::borrow::Cow<'a, [u16]>; 3]);

impl PackedPlanes<'_> {
    pub(crate) fn as_planes(&self, cfg: &KeyFrameConfig) -> KeyFramePlanes<'_> {
        let [y, u, v] = &self.0;
        let (cw, ch) = cfg.chroma_dims();
        KeyFramePlanes::new(&y[..cfg.width * cfg.height], &u[..cw * ch], &v[..cw * ch])
    }
}

pub(crate) fn reserve_samples(width: usize, height: usize) -> Result<Vec<u16>, KeyFrameError> {
    let bytes = width
        .saturating_mul(height)
        .saturating_mul(size_of::<u16>());
    let mut samples = Vec::new();
    let count = width
        .checked_mul(height)
        .ok_or(KeyFrameError::AllocFailed { bytes })?;
    samples
        .try_reserve_exact(count)
        .map_err(|_| KeyFrameError::AllocFailed { bytes })?;
    Ok(samples)
}

/// Why [`encode_key_frame`] refused. Every variant is a configuration this
/// module has no gate for — never a silent fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeyFrameError {
    /// A plane length did not match the config's dimensions.
    PlaneSize {
        /// 0 = Y, 1 = U, 2 = V.
        plane: usize,
        /// What the config implies.
        expected: usize,
        /// What was handed in.
        got: usize,
    },
    /// A plane's row stride is smaller than its active width.
    PlaneStride {
        /// 0 = Y, 1 = U, 2 = V.
        plane: usize,
        /// Active width in samples.
        width: usize,
        /// Row stride in samples.
        stride: usize,
    },
    /// A config field is outside this shell's gated envelope. Carries the
    /// field name and the reason.
    Unsupported(&'static str),
    /// The caller's cooperative stop token asked the encode to stop. No stream
    /// is produced; whatever had been coded is discarded.
    Cancelled(enough::StopReason),
    /// A source sample exceeds what the configured bit depth can represent.
    ///
    /// The planes are `&[u16]` whatever the bit depth, so nothing in the TYPE
    /// stops a caller handing 16-bit samples to a `bit_depth: 8` encode — and a
    /// caller that forgot to shift a 16-bit source does exactly that. It is not
    /// a harmless mistake: the distortion kernels square the residual in `i32`
    /// (`aom_dsp::dist::highbd_variance64_scalar`, mirroring libaom's own
    /// `int` multiply), which is well defined only while `|diff| <= 2^bd`.
    /// Past that the port's debug build PANICS on the overflow and a release
    /// build wraps — so this is refused up front, by name.
    SampleRange {
        /// 0 = Y, 1 = U, 2 = V.
        plane: usize,
        /// The largest value the configured bit depth can represent.
        max: u16,
        /// The offending sample.
        got: u16,
    },
    /// The pre-flight reservation failed under [`AllocMode::Fallible`] — the
    /// machine does not have the memory this encode needs right now.
    ///
    /// The only variant for which [`KeyFrameError::is_transient`] is TRUE: the
    /// caller changed nothing and the same call may succeed later.
    AllocFailed {
        /// The reservation that failed, in bytes.
        bytes: usize,
    },
    /// An internal bookkeeping invariant failed — unreachable on any
    /// caller-producible configuration (e.g. the tile grid covers every
    /// superblock by construction); it exists so a broken invariant reports
    /// rather than panics.
    InternalInvariant(&'static str),
    /// A caller-supplied [`EncodeLimits`] cap would be exceeded. Refused before
    /// anything is allocated.
    LimitExceeded {
        /// Which cap: `"pixels"`, `"width"`, `"height"` or `"memory_bytes"`.
        what: &'static str,
        /// What this configuration needs (or is estimated to need).
        actual: u64,
        /// The cap the caller set.
        max: u64,
    },
}

impl KeyFrameError {
    /// A stable, machine-readable CATEGORY for this failure.
    ///
    /// The decoder has had `DecodeError::category` since the zen hardening
    /// work, for the reason its module doc gives: a consumer that collapses
    /// every failure into one opaque code cannot decide what to do next. The
    /// encoder's consumer is a backend router, and the four categories below are
    /// exactly the four decisions it has to make:
    ///
    /// | category | what a router should do |
    /// |---|---|
    /// | `unsupported` | route to another backend; retrying here cannot help |
    /// | `invalid-input` | a caller bug (plane sizes) — surface it, do not retry |
    /// | `limit-exceeded` | retry with a larger budget, or route elsewhere |
    /// | `cancelled` | the caller asked; do NOT retry automatically |
    ///
    /// Strings, not an enum, and matching the decoder's spelling — the
    /// integration crate owns the mapping onto its own category type, and a
    /// `&'static str` cannot force a breaking change on it when a variant is
    /// added here.
    pub fn category(&self) -> &'static str {
        match self {
            KeyFrameError::PlaneSize { .. }
            | KeyFrameError::PlaneStride { .. }
            | KeyFrameError::SampleRange { .. } => "invalid-input",
            KeyFrameError::Unsupported(_) => "unsupported",
            KeyFrameError::LimitExceeded { .. } => "limit-exceeded",
            KeyFrameError::AllocFailed { .. } => "alloc-failed",
            KeyFrameError::Cancelled(_) => "cancelled",
            KeyFrameError::InternalInvariant(_) => "internal",
        }
    }

    /// Whether retrying this exact call could ever succeed without the CALLER
    /// changing something.
    ///
    /// `false` for every current variant, and that is the useful answer: each
    /// one names something the caller must change (the configuration, the
    /// planes, the budget, or its own mind). It exists so a router does not
    /// have to enumerate variants to learn "do not loop on this", and so that a
    /// future genuinely-transient variant (an allocation failure, say) has an
    /// obvious place to say otherwise.
    pub fn is_transient(&self) -> bool {
        match self {
            KeyFrameError::PlaneSize { .. }
            | KeyFrameError::PlaneStride { .. }
            | KeyFrameError::SampleRange { .. }
            | KeyFrameError::Unsupported(_)
            | KeyFrameError::LimitExceeded { .. }
            | KeyFrameError::InternalInvariant(_)
            | KeyFrameError::Cancelled(_) => false,
            // The one variant the CALLER need not change anything to get past.
            KeyFrameError::AllocFailed { .. } => true,
        }
    }
}

impl core::error::Error for KeyFrameError {}

impl From<enough::StopReason> for KeyFrameError {
    fn from(reason: enough::StopReason) -> Self {
        KeyFrameError::Cancelled(reason)
    }
}

impl enough::AsStopReason for KeyFrameError {
    fn as_stop_reason(&self) -> Option<enough::StopReason> {
        match self {
            KeyFrameError::Cancelled(reason) => Some(*reason),
            _ => None,
        }
    }
}

impl core::fmt::Display for KeyFrameError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            KeyFrameError::PlaneSize {
                plane,
                expected,
                got,
            } => write!(f, "plane {plane}: expected {expected} samples, got {got}"),
            KeyFrameError::PlaneStride {
                plane,
                width,
                stride,
            } => write!(f, "plane {plane}: stride {stride} is below width {width}"),
            KeyFrameError::SampleRange { plane, max, got } => write!(
                f,
                "plane {plane}: sample {got} exceeds the bit depth's maximum {max} \
                 (a 16-bit source handed to a lower-depth encode?)"
            ),
            KeyFrameError::Unsupported(what) => write!(f, "outside the gated envelope: {what}"),
            KeyFrameError::Cancelled(r) => write!(f, "cancelled by the caller's stop token: {r:?}"),
            KeyFrameError::AllocFailed { bytes } => {
                write!(f, "allocation of {bytes} bytes failed (out of memory)")
            }
            KeyFrameError::LimitExceeded { what, actual, max } => {
                write!(f, "exceeds the caller's {what} limit: {actual} > {max}")
            }
            KeyFrameError::InternalInvariant(what) => {
                write!(
                    f,
                    "internal invariant failed: {what} (a bug — please report)"
                )
            }
        }
    }
}

/// `get_msb(n) + 1` for `n > 0`, else 0 (`common.h` `get_unsigned_bits`, as
/// `init_seq_coding_tools` uses it for `num_bits_width/height`).
fn num_bits_for_dim(dim: i32) -> u32 {
    if dim > 1 {
        (32 - (dim as u32 - 1).leading_zeros()).max(1)
    } else {
        1
    }
}

/// Fixed overhead of any encode, in bytes — the tables, contexts and scratch
/// that do not scale with the frame. MEASURED at **440,372 B** for a 1x1 frame
/// (2026-09-24; 610,974 B when first fitted); rounded up to 1 MiB.
const ESTIMATE_FIXED_BYTES: u64 = 1 << 20;

/// Bytes per PADDED luma sample — the plane buffers, recon, CDEF/LR staging
/// and everything else keyed on [`KeyFrameConfig::padded_plane_geometry`].
/// MEASURED 2026-09-24 from the aspect-extreme pair (8320x64 vs 64x8320:
/// identical pixel count, 2.10M more padded samples on the tall cell,
/// 30.2 MB more peak) at **14.4 B/padded sample**; 16 is the bound.
///
/// **History, so nobody re-derives it:** the 2026-09-08 fit was a single
/// padded-sample term at 64 B (observed 21.5..37.2). Between 2026-09-15 and
/// 2026-09-17 the perf programme made the encoder retain state per coded LEAF
/// for the whole frame — `e1a97fe` keeps every intra leaf's coefficient
/// payload (`EncodeIntraPlaneOutcome`, `encode_intra.rs`) so the pack pass
/// replays instead of re-encoding, and the partition tree keeps each leaf's
/// outcome (`SbTree`, `partition_pick.rs`) — which is a per-PIXEL term the
/// old model had no slot for. heaptrack at 1024x1024 `--cpu-used 0`
/// (225 MB process peak): retained plane outcomes 72 MB, the y/u/v walk
/// outputs 65 MB, the partition tree 25 MB. The estimate under-stated
/// 256x256 by 1.8x for nine days; `encode_limits_and_estimate` caught it the
/// first time the workspace gate ran on the branch. The retention was then
/// COMPACTED (`encode_sb::RetainedLeaf`: 12-byte txb headers + one `i16`
/// slab of the eob > 0 levels, nothing else) — 1024x1024 `--cpu-used 0` on
/// noise went 222 MB -> 66.7 MB against `origin/main`'s 54.5 MB on the
/// identical cell, and 256x256 `--cpu-used 6` 11.3 MB -> 3.1 MB against
/// main's 3.0 MB. What remains above main is the quantized coefficients
/// themselves, which is the price of replaying the pack instead of
/// re-encoding it.
const ESTIMATE_BYTES_PER_PADDED_SAMPLE: u64 = 16;

/// Bytes per coded PIXEL retained for the frame, by speed band, after the
/// padded term is taken out. MEASURED 2026-09-24 with the compact retention
/// (`(peak - fixed - padded*16) / pixels`, bd8, noise content = the most
/// leaves and the fullest eobs): `--cpu-used` 0/3 = 33..46 (256²..1024²
/// 4:2:0), 6 = 11..27 (4:2:0), 33 (4:4:4 at 1024²), 9 = 5..11. The full-RD
/// band (<= 5) keeps winner/tx-type maps the fast bands drop. Bounds with a
/// >= 1.28x per-cell margin: 56 + chroma term below for <= 5, 32 + chroma
/// > for >= 6.
#[allow(non_snake_case)]
const fn ESTIMATE_LEAF_BYTES_PER_PIXEL(cpu_used: i32) -> u64 {
    if cpu_used <= 5 { 56 } else { 32 }
}

/// The chroma share of the per-pixel term, per coded sample-per-pixel
/// (doubled: 4:2:0 = 3, 4:4:4 = 6). MEASURED at 1024² `--cpu-used 6`: 4:2:0
/// 23.7 B/px against 4:4:4 32.9 B/px, i.e. ~6 B per extra sample-per-pixel.
/// 8 x (spp*2)/2: 4:2:0 adds 12, 4:4:4 adds 24, mono adds 8.
const ESTIMATE_LEAF_BYTES_PER_SAMPLE_X2: u64 = 8;

/// Per additional worker (`threads > 1`). MEASURED 2026-09-24 at 1024² s3
/// x4 and 512² s6 x8 (`encode_limits_and_estimate` grid): the threaded peak
/// is byte-identical to the serial one — the bands hand out slices of the
/// same buffers and the peak sits in a serial phase — so this term is
/// headroom for a future per-worker context, not a fit.
const ESTIMATE_BYTES_PER_EXTRA_WORKER: u64 = 1 << 20;

/// The most the estimate may exceed a MEASURED peak by, as a multiple, before
/// `encode_limits_and_estimate` fails it. Without a ceiling an "upper bound"
/// can always be satisfied by returning a huge number, which would make the
/// limit useless to a router; with one, the bound has to stay honest.
///
/// 6 is set above the worst measured slack (4.0x, at 1x1 where the fixed term
/// is the whole answer) with room for allocator variation, and well under the
/// point where the number stops being decision-useful.
pub const ESTIMATE_MAX_SLACK: f64 = 6.0;

/// A side-effect-free estimate of an encode's cost, for a caller deciding
/// whether to attempt it.
///
/// **What this is:** an UPPER BOUND on peak heap allocated by the encode,
/// ABOVE the caller's own source planes, derived from the configuration alone.
///
/// **What it is not:** a prediction, a measurement of THIS machine, or a
/// promise that the allocation will succeed. It is deliberately conservative —
/// measured slack over the fitted grid is up to 4x on the smallest frames,
/// where the fixed term dominates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodeEstimate {
    /// Upper bound on peak heap bytes above the caller's source planes.
    pub peak_memory_bytes: u64,
}

/// The largest frame dimension a sequence header can code. AV1 5.5.1 writes
/// `frame_width_bits_minus_1` / `frame_height_bits_minus_1` as `f(4)`, so the
/// bit-width is at most 16 and `max_frame_width_minus_1` at most `2^16 - 1`.
pub const MAX_FRAME_DIM: usize = 1 << 16;

/// `CEIL_POWER_OF_TWO(value, n)`.
fn ceil_power_of_two(value: i32, n: u32) -> i32 {
    (value + (1 << n) - 1) >> n
}

/// `tile_log2(blk_size, target)` (`tile_common.c:32`).
fn tile_log2(blk_size: i32, target: i32) -> i32 {
    let mut k = 0;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

/// `mi_params->mi_cols` / `mi_rows` for a frame dimension in pixels
/// (`av1_set_mb_mi`: the 8px-aligned size in 4px mi units).
fn mi_dim(px: i32) -> i32 {
    ((px + 7) & !7) >> 2
}

/// `av1_get_tile_limits` + `av1_set_tile_info` + `av1_calculate_tile_cols` /
/// `av1_calculate_tile_rows` (`tile_common.c`) for the UNIFORM-spacing grid
/// libaom's encoder always emits at the default `--tile-columns/--tile-rows`.
///
/// `tile_cols_log2_cfg` / `tile_rows_log2_cfg` are the `AV1E_SET_TILE_COLUMNS` /
/// `_ROWS` values (0 by default); `av1_set_tile_info` takes
/// `AOMMAX(cfg, min_log2_*)`, so a frame whose limits force a split still gets
/// the right grid.
#[cfg(feature = "__internals")]
pub fn derive_tile_info(
    mi_cols: i32,
    mi_rows: i32,
    mib_size_log2: u32,
    tile_cols_log2_cfg: i32,
    tile_rows_log2_cfg: i32,
) -> TileInfoHeader {
    derive_tile_info_impl(
        mi_cols,
        mi_rows,
        mib_size_log2,
        tile_cols_log2_cfg,
        tile_rows_log2_cfg,
    )
}

#[cfg(not(feature = "__internals"))]
pub(crate) fn derive_tile_info(
    mi_cols: i32,
    mi_rows: i32,
    mib_size_log2: u32,
    tile_cols_log2_cfg: i32,
    tile_rows_log2_cfg: i32,
) -> TileInfoHeader {
    derive_tile_info_impl(
        mi_cols,
        mi_rows,
        mib_size_log2,
        tile_cols_log2_cfg,
        tile_rows_log2_cfg,
    )
}

fn derive_tile_info_impl(
    mi_cols: i32,
    mi_rows: i32,
    mib_size_log2: u32,
    tile_cols_log2_cfg: i32,
    tile_rows_log2_cfg: i32,
) -> TileInfoHeader {
    const MAX_TILE_WIDTH: i32 = 4096;
    const MAX_TILE_AREA: i32 = 4096 * 2304;
    const MAX_TILE_COLS: i32 = 64;
    const MAX_TILE_ROWS: i32 = 64;
    let sb_cols = ceil_power_of_two(mi_cols, mib_size_log2);
    let sb_rows = ceil_power_of_two(mi_rows, mib_size_log2);
    let sb_size_log2 = mib_size_log2 as i32 + 2;
    let max_width_sb = MAX_TILE_WIDTH >> sb_size_log2;
    let max_tile_area_sb = MAX_TILE_AREA >> (2 * sb_size_log2);
    let min_log2_cols = tile_log2(max_width_sb, sb_cols);
    let max_log2_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
    let max_log2_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
    let min_log2_tiles = tile_log2(max_tile_area_sb, sb_cols * sb_rows).max(min_log2_cols);

    let mut t = TileInfoHeader {
        mi_cols,
        mi_rows,
        mib_size_log2,
        uniform_spacing: true,
        min_log2_cols,
        max_log2_cols,
        min_log2_rows: 0,
        max_log2_rows,
        max_width_sb,
        max_height_sb: (max_tile_area_sb / max_width_sb.max(1)).max(1),
        ..Default::default()
    };
    // `set_tile_info` (`av1/encoder/encoder.c:382-392`), which is STRICTER than
    // `av1_get_tile_limits`' own `min_log2_cols`:
    //
    //   log2_cols = AOMMAX(tile_columns, tiles->min_log2_cols);
    //   int min_log2_cols = 0;
    //   for (; (max_width_sb << min_log2_cols) <= sb_cols; ++min_log2_cols) {}
    //   log2_cols = AOMMAX(log2_cols, min_log2_cols);
    //   log2_cols = AOMMIN(log2_cols, max_log2_cols);
    //
    // Note the `<=`, where `tile_log2` uses `<`. They differ by exactly one
    // when `sb_cols` is an exact multiple-by-power-of-two of `max_width_sb` —
    // i.e. at a frame EXACTLY `MAX_TILE_WIDTH` wide (4096 px at SB64: sb_cols
    // == 64 == max_width_sb, `tile_log2` says 0 tiles-log2 and this loop says
    // 1). Without it a 4096-wide frame codes ONE tile where real aomenc codes
    // two.
    t.log2_cols = tile_cols_log2_cfg.max(min_log2_cols);
    let mut strict_min_log2_cols = 0i32;
    while (max_width_sb << strict_min_log2_cols) <= sb_cols {
        strict_min_log2_cols += 1;
    }
    t.log2_cols = t.log2_cols.max(strict_min_log2_cols).min(max_log2_cols);
    // av1_calculate_tile_cols.
    let size_sb_c = ceil_power_of_two(sb_cols, t.log2_cols as u32);
    let mut start_sb = 0;
    let mut i = 0usize;
    while start_sb < sb_cols {
        t.col_start_sb[i] = start_sb;
        start_sb += size_sb_c;
        i += 1;
    }
    t.cols = i;
    t.col_start_sb[i] = sb_cols;
    t.min_log2_rows = (min_log2_tiles - t.log2_cols).max(0);
    t.max_height_sb = sb_rows >> t.min_log2_rows;
    // av1_set_tile_info + av1_calculate_tile_rows.
    t.log2_rows = tile_rows_log2_cfg.max(t.min_log2_rows).min(max_log2_rows);
    let size_sb_r = ceil_power_of_two(sb_rows, t.log2_rows as u32);
    let mut start_sb = 0;
    let mut j = 0usize;
    while start_sb < sb_rows {
        t.row_start_sb[j] = start_sb;
        start_sb += size_sb_r;
        j += 1;
    }
    t.rows = j;
    t.row_start_sb[j] = sb_rows;
    t
}

/// Author the sequence header from the config alone — `init_seq_coding_tools`
/// (`encoder.c:587`) + `av1_change_config`'s color-config fill, for the
/// one-frame still-picture envelope this shell encodes.
///
/// Everything the reduced still-picture header does NOT code (frame-id lengths,
/// the inter tool-enable bits, order-hint config) is set to the value C's init
/// leaves in `seq_params` anyway, so the struct is honest even where the bits
/// are absent.
#[cfg(feature = "__internals")]
pub fn derive_sequence_header(cfg: &KeyFrameConfig) -> SequenceHeaderObu {
    derive_sequence_header_impl(cfg)
}

#[cfg(not(feature = "__internals"))]
pub(crate) fn derive_sequence_header(cfg: &KeyFrameConfig) -> SequenceHeaderObu {
    derive_sequence_header_impl(cfg)
}

fn derive_sequence_header_impl(cfg: &KeyFrameConfig) -> SequenceHeaderObu {
    let w = cfg.width as i32;
    let h = cfg.height as i32;
    // `still_picture = !force_video_mode && limit == 1`; `reduced_still_picture_hdr
    // = still_picture && !full_still_picture_hdr` (encoder.c:594-597).
    let reduced_still_picture_hdr = true;
    let level = crate::seq_level::seq_header_seq_level_idx(
        w,
        h,
        crate::seq_level::STILL_PICTURE_FPS,
        crate::seq_level::SEQ_LEVEL_MAX,
    );
    SequenceHeaderObu {
        profile: cfg.profile(),
        still_picture: true,
        reduced_still_picture_hdr,
        // `timing_info_present` is `--timing-info != unspecified` (default off);
        // with it off the decoder-model / display-model blocks are unreachable.
        timing_info_present: false,
        timing_info: TimingInfoHeader {
            num_units_in_display_tick: 0,
            time_scale: 0,
            equal_picture_interval: false,
            num_ticks_per_picture: 1,
        },
        decoder_model_info_present_flag: false,
        // `av1_cx_iface`'s zero-init: the three `-1` length fields are written
        // as `len - 1`, so 1 is the value a fresh decoder-model block carries.
        decoder_model_info: DecoderModelInfo {
            encoder_decoder_buffer_delay_length: 1,
            num_units_in_decoding_tick: 0,
            buffer_removal_time_length: 1,
            frame_presentation_time_length: 1,
        },
        display_model_info_present_flag: false,
        operating_points_cnt_minus_1: 0,
        operating_point_idc: [0; 32],
        // set_bitstream_level_tier writes the SAME level into every operating
        // point (encoder.c:538-546); only op 0 exists here.
        seq_level_idx: [level; 32],
        tier: [0; 32],
        op_decoder_model_param_present: [false; 32],
        op_display_model_param_present: [false; 32],
        op_decoder_buffer_delay: [0; 32],
        op_encoder_buffer_delay: [0; 32],
        op_low_delay_mode_flag: [false; 32],
        op_initial_display_delay: [0; 32],
        seq_header: SequenceHeaderParams {
            num_bits_width: num_bits_for_dim(w),
            num_bits_height: num_bits_for_dim(h),
            max_frame_width: w,
            max_frame_height: h,
            reduced_still_picture_hdr,
            // `!reduced_still_picture_hdr && !large_scale_tile &&
            // error_resilient_mode` (encoder.c:601) -> false here.
            frame_id_numbers_present_flag: false,
            // FRAME_ID_LENGTH / DELTA_FRAME_ID_LENGTH: set unconditionally by
            // init_seq_coding_tools (:625-626) but never CODED in a reduced
            // still-picture header.
            delta_frame_id_length: 14,
            frame_id_length: 15,
            sb_size_128: cfg.sb_size_128,
            // `--enable-filter-intra` / `--enable-intra-edge-filter` default on
            // (`av1_cx_iface` extra_cfg defaults).
            enable_filter_intra: cfg.tools.enable_filter_intra,
            enable_intra_edge_filter: cfg.tools.enable_intra_edge_filter,
            // The inter tool bits are not coded in a reduced still-picture
            // header; C's own init leaves them at the ALLINTRA-forced 0
            // (`av1_cx_iface.c` turns the inter tools off for usage 2).
            enable_interintra_compound: false,
            enable_masked_compound: false,
            enable_warped_motion: false,
            enable_dual_filter: false,
            // reduced_still_picture_hdr forces order hint off (encoder.c:606-610).
            enable_order_hint: false,
            enable_dist_wtd_comp: false,
            enable_ref_frame_mvs: false,
            // Both forced to SELECT by init_seq_coding_tools (:599-600, :607-609).
            force_screen_content_tools: 2,
            force_integer_mv: 2,
            order_hint_bits_minus_1: -1,
            // `--enable-superres` defaults off for a still encode; a fixed
            // `--superres-mode` sets the sequence bit.
            enable_superres: cfg.superres_denom != 0,
            enable_cdef: cfg.enable_cdef,
            // `av1_set_speed_features_framesize_independent`'s epilogue
            // (speed_features.c:2746-2758, `if (!seq_params_locked)`):
            //   seq->enable_restoration &= (!disable_wiener_filter ||
            //                               !disable_sgr_filter)
            // and the ALLINTRA cascade sets BOTH disables at speed >= 5
            // (`set_allintra_speed_features_framesize_independent`), so the
            // SEQUENCE-HEADER bit is cleared there regardless of
            // `--enable-restoration`. (The `num_workers > 1` twin at :2740 is
            // dead for this oracle: `CONFIG_MULTITHREAD=0` and `g_threads = 1`.)
            // MEASURED 2026-09-02: without this the standalone encode diverged
            // from real aomenc on EVERY `--enable-restoration=1` cell at speed
            // 5..9 and byte-matched at 0..4.
            //
            // The same epilogue also clears `enable_dual_filter` and
            // `enable_interintra_compound`; neither is coded in a reduced
            // still-picture header, so both are byte-inert here.
            enable_restoration: cfg.enable_restoration && cfg.cpu_used < 5,
        },
        color_config: ColorConfigParams {
            bit_depth: i32::from(cfg.bit_depth),
            profile: cfg.profile(),
            monochrome: cfg.monochrome,
            // Defaults are AOM_CICP_*_UNSPECIFIED (2/2/2) + AOM_CR_STUDIO_RANGE,
            // which is what an unconfigured encode emits: `write_color_config`
            // then codes "no colour description" plus one range bit.
            // `validate_configuration` bounds each to <= 255 (they are f(8)),
            // so the narrowing cannot lose a bit.
            color_primaries: cfg.color.color_primaries as i32,
            transfer_characteristics: cfg.color.transfer_characteristics as i32,
            matrix_coefficients: cfg.color.matrix_coefficients as i32,
            color_range: cfg.color.full_range,
            subsampling_x: cfg.ss_x as i32,
            subsampling_y: cfg.ss_y as i32,
            // AOM_CSP_UNKNOWN.
            chroma_sample_position: i32::from(cfg.color.chroma_sample_position),
            separate_uv_delta_q: false,
        },
        film_grain_params_present: cfg.film_grain.is_some(),
    }
}

/// Author the frame header from the config + the sequence header, with the
/// post-search fields (`loopfilter.filter_level*`, `tx_mode_select`) left at
/// their pre-search values for [`encode_key_frame`] to fill from its own
/// reconstruction and winner trees.
///
/// `allow_screen_content_tools` is the caller's already-derived
/// [`ScreenContentDecision`] (it needs the source pixels, which this function
/// does not take).
#[cfg(feature = "__internals")]
pub fn derive_frame_header(
    cfg: &KeyFrameConfig,
    seq: &SequenceHeaderObu,
    sct: &ScreenContentDecision,
    tile_info: TileInfoHeader,
) -> FrameHeaderObu {
    derive_frame_header_with_quantizer(cfg, seq, sct, tile_info, None)
}

fn derive_frame_header_with_quantizer(
    cfg: &KeyFrameConfig,
    seq: &SequenceHeaderObu,
    sct: &ScreenContentDecision,
    tile_info: TileInfoHeader,
    qindex: Option<i32>,
) -> FrameHeaderObu {
    let s = &seq.seq_header;
    let cc = &seq.color_config;
    let superres = cfg.superres_denom != 0;
    let coded_w = cfg.coded_width() as i32;
    let allintra = cfg.usage == 2;
    let base_qindex = if let Some(qindex) = qindex {
        qindex
    } else if !allintra && !seq.still_picture {
        use crate::ratectrl::{FrameQParams, SuperresMode};

        let frame = FrameQParams {
            bit_depth: cfg.bit_depth,
            coded_width: coded_w,
            coded_height: s.max_frame_height,
            width: coded_w,
            height: s.max_frame_height,
            rtc_mode: false,
            screen_content: sct.is_screen_content_type,
            superres_mode: if superres {
                SuperresMode::Fixed
            } else {
                SuperresMode::None
            },
            superres_denom: if superres {
                i32::from(cfg.superres_denom)
            } else {
                8
            },
            large_scale: false,
            refresh_golden: false,
            refresh_alt_ref: false,
        };
        crate::rc::base_qindex_lowdelay_key_from_cq(cfg.cq_level, &frame)
    } else {
        crate::rc::base_qindex_from_cq(cfg.cq_level)
    };
    // `av1_set_quantizer` (av1_quantize.c:878): the chroma delta-q ramps (under
    // `--enable-chroma-deltaq`, per tune and subsampling) and the frame QM
    // levels (`aom_get_qmlevel_allintra` / `_luma_ssimulacra2` / `_444_chroma`
    // per tune). `delta_q_present` only matters at q == 0, where delta-q is
    // inert anyway, so `false` is exact here.
    let (qm_min, qm_max) = cfg.quality.qm.unwrap_or((4, 10));
    let qs = aom_dsp::quant::av1_set_quantizer(
        qm_min,
        qm_max,
        base_qindex,
        cfg.quality.chroma_deltaq,
        /*is_allintra=*/ allintra,
        cfg.quality.tune.quant_tuning(),
        cfg.ss_x as i32,
        cfg.ss_y as i32,
        cc.separate_uv_delta_q,
        /*delta_q_present=*/ false,
    );
    let (u_dc, u_ac, v_dc, v_ac) = if cfg.monochrome {
        (0, 0, 0, 0)
    } else {
        (
            qs.u_dc_delta_q,
            qs.u_ac_delta_q,
            qs.v_dc_delta_q,
            qs.v_ac_delta_q,
        )
    };
    // `frame_is_coded_lossless`: base_qindex 0 and all five plane deltas 0
    // (a chroma delta at q == 0 is not produced by any ramp).
    let coded_lossless =
        base_qindex == 0 && (qs.y_dc_delta_q, u_dc, u_ac, v_dc, v_ac) == (0, 0, 0, 0, 0);
    let grain = cfg.film_grain.map(|mut g| {
        // Context fields are NOT in a grain table — C derives them from the
        // seq/frame header (`av1_add_film_grain` context).
        g.monochrome = cfg.monochrome;
        g.subsampling_x = cfg.ss_x as i32;
        g.subsampling_y = cfg.ss_y as i32;
        g.is_inter_frame = false;
        g
    });
    FrameHeaderObu {
        prefix: FrameHeaderPrefix {
            reduced_still_picture_hdr: seq.reduced_still_picture_hdr,
            show_existing_frame: false,
            existing_fb_idx_to_show: 0,
            decoder_model_info_present_flag: seq.decoder_model_info_present_flag,
            equal_picture_interval: seq.timing_info.equal_picture_interval,
            frame_presentation_time: 0,
            frame_presentation_time_length: seq.decoder_model_info.frame_presentation_time_length
                as u32,
            frame_id_numbers_present_flag: s.frame_id_numbers_present_flag,
            frame_id_length: s.frame_id_length as u32,
            display_frame_id: 0,
            frame_type: 0, // KEY_FRAME
            show_frame: true,
            showable_frame: false,
            error_resilient_mode: false,
            // `--cdf-update-mode=0` codes `disable_cdf_update = 1` (encoder.c:4375).
            disable_cdf_update: cfg.tools.cdf_update_mode == 0,
            force_screen_content_tools: s.force_screen_content_tools,
            allow_screen_content_tools: sct.allow_screen_content_tools,
            force_integer_mv: s.force_integer_mv,
            // `cur_frame_force_integer_mv` is intra-only-forced 0 for a KEY
            // frame (`av1_setup_frame_features`).
            cur_frame_force_integer_mv: false,
            superres_upscaled_width: s.max_frame_width,
            superres_upscaled_height: s.max_frame_height,
            max_frame_width: s.max_frame_width,
            max_frame_height: s.max_frame_height,
            current_frame_id: 0,
            enable_order_hint: s.enable_order_hint,
            order_hint: 0,
            order_hint_bits_minus_1: s.order_hint_bits_minus_1,
            primary_ref_frame: PRIMARY_REF_NONE,
            buffer_removal_time_present: false,
            operating_points_cnt_minus_1: seq.operating_points_cnt_minus_1,
            op_decoder_model_param_present: seq.op_decoder_model_param_present,
            operating_point_idc: seq.operating_point_idc,
            temporal_layer_id: 0,
            spatial_layer_id: 0,
            buffer_removal_times: [0; 32],
            buffer_removal_time_length: seq.decoder_model_info.buffer_removal_time_length as u32,
            // A shown KEY frame refreshes every slot; not CODED for
            // `frame_type == KEY && show_frame` (write_frame_header_prefix).
            refresh_frame_flags: 0xff,
            ref_frame_map_order_hint: [0; 8],
        },
        allow_screen_content_tools: sct.allow_screen_content_tools,
        // `allow_intrabc` is decided AFTER the frame: C sets the header bit
        // from `cpi->intrabc_used` at the end of `av1_encode_frame`
        // (encodeframe.c:2442), so a header derived BEFORE the search cannot
        // know it. `encode_key_frame` overwrites this from its own winner trees
        // once phase 1 has run, exactly as it does for `tx_mode_select`; the
        // SEARCH-time decision rides in `sct.allow_intrabc` throughout.
        allow_intrabc: false,
        // `av1_superres_scaled(cm)`: the coded width differs from the upscaled.
        superres_scaled: superres && coded_w != s.max_frame_width,
        frame_size: FrameSizeHeader {
            frame_size_override: false,
            num_bits_width: s.num_bits_width,
            num_bits_height: s.num_bits_height,
            superres_upscaled_width: s.max_frame_width,
            superres_upscaled_height: s.max_frame_height,
            enable_superres: s.enable_superres,
            // SCALE_NUMERATOR (8) — "no superres scaling" — or the fixed denominator.
            scale_denominator: if superres {
                i32::from(cfg.superres_denom)
            } else {
                8
            },
            // `render_and_frame_size_different`: the render size equals the
            // frame size, so nothing is coded.
            scaling_active: false,
            render_width: s.max_frame_width,
            render_height: s.max_frame_height,
        },
        tile_info,
        context_update_tile_id: 0,
        tile_size_bytes: 1,
        quant: QuantParamsHeader {
            base_qindex,
            y_dc_delta_q: qs.y_dc_delta_q,
            u_dc_delta_q: u_dc,
            u_ac_delta_q: u_ac,
            v_dc_delta_q: v_dc,
            v_ac_delta_q: v_ac,
            using_qmatrix: cfg.quality.qm.is_some(),
            qmatrix_level_y: qs.qmatrix_level_y,
            qmatrix_level_u: qs.qmatrix_level_u,
            qmatrix_level_v: qs.qmatrix_level_v,
        },
        num_planes: cfg.num_planes(),
        separate_uv_delta_q: cc.separate_uv_delta_q,
        segmentation: Default::default(),
        delta_q: DeltaQParams {
            base_qindex,
            delta_q_present: false,
            delta_q_res: 1,
            allow_intrabc: false,
            delta_lf_present: false,
            delta_lf_res: 1,
            delta_lf_multi: false,
        },
        all_lossless: coded_lossless,
        coded_lossless,
        loopfilter: LoopfilterHeader {
            allow_intrabc: false,
            // Filled by `encode_key_frame` from `pick_filter_level`.
            filter_level: [0, 0],
            filter_level_u: 0,
            filter_level_v: 0,
            sharpness_level: 0,
            // `av1_loop_filter_frame_init`: a frame with no primary ref starts
            // from the defaults with mode/ref deltas ENABLED and unchanged, so
            // `mode_ref_delta_update` is false and no delta bits are coded.
            mode_ref_delta_enabled: true,
            mode_ref_delta_update: false,
            ref_deltas: KF_REF_DELTAS,
            mode_deltas: KF_MODE_DELTAS,
            last_ref_deltas: KF_REF_DELTAS,
            last_mode_deltas: KF_MODE_DELTAS,
        },
        cdef: CdefHeader {
            enable_cdef: s.enable_cdef,
            allow_intrabc: false,
            cdef_damping: 3,
            cdef_bits: 0,
            nb_cdef_strengths: 1,
            cdef_strengths: [0; 8],
            cdef_uv_strengths: [0; 8],
        },
        restoration: RestorationHeader {
            enable_restoration: s.enable_restoration,
            allow_intrabc: false,
            frame_restoration_type: [0; 3],
            sb_size_128: s.sb_size_128,
            restoration_unit_size: [256, 256, 256],
            subsampling_x: cc.subsampling_x,
            subsampling_y: cc.subsampling_y,
        },
        // Filled by `encode_key_frame` after the txb_split_count flip.
        tx_mode_select: !coded_lossless,
        reference_mode_select: false,
        skip_mode_allowed: false,
        derive_skip_mode_allowed: false,
        skip_mode_flag: false,
        might_allow_warped_motion: false,
        allow_warped_motion: false,
        // `--reduced-tx-type-set` (encodeframe.c:2712).
        reduced_tx_set_used: cfg.tools.reduced_tx_type_set,
        global_motion: Default::default(),
        ref_global_motion: Default::default(),
        film_grain_params_present: grain.is_some(),
        film_grain: grain.unwrap_or_default(),
        large_scale: false,
        refresh_frame_context_disabled: seq.reduced_still_picture_hdr
            || cfg.tools.cdf_update_mode == 0,
        inter_ref: Default::default(),
        frame_size_with_refs: Default::default(),
        cur_frame_force_integer_mv: false,
        allow_high_precision_mv: false,
        interp_filter: 0,
        switchable_motion_mode: false,
        might_allow_ref_frame_mvs: false,
        allow_ref_frame_mvs: false,
    }
}

/// Count coded leaves whose transform is smaller than their block maximum.
/// This is libaom's `txb_split_count` on the intra path. On the inter path
/// each leaf can have multiple splits. The frame header needs to know
/// whether the count is zero.
///
/// Used for `av1_encode_frame`'s post-frame `tx_mode` flip
/// (`encodeframe.c:2797`): `TX_MODE_SELECT && txb_split_count == 0` →
/// `TX_MODE_LARGEST`.
///
/// **CODED is load-bearing.** The walk carries the same frame-bound guards
/// `stamp_lf_tree` (`crate::lf_search`) and the pack walk use: a `Split` child
/// or rect sub-block whose origin is off-frame is never coded by C's
/// `encode_sb` (`partition_search.c:1583`) and therefore never contributes.
/// Counting one is not merely a miscount — those tree slots hold placeholder
/// winners whose `tx_size` is unrelated to their `bsize`. (Found on the first
/// partial-superblock cell, `128x96 4:4:4`, when [`count_leaf`] still went
/// through `tx_size_to_depth`, whose `depth <= MAX_TX_DEPTH` assert those
/// placeholders tripped; the guards are still required for the count to be
/// C's, they just no longer have an assert announcing their absence.)
#[cfg(feature = "__internals")]
pub fn txb_split_count(
    trees: &[SbTree],
    mi_rows: i32,
    mi_cols: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
) -> u32 {
    txb_split_count_impl(trees, mi_rows, mi_cols, n_sb_cols, sb_mi, sb_size)
}

#[cfg(not(feature = "__internals"))]
pub(crate) fn txb_split_count(
    trees: &[SbTree],
    mi_rows: i32,
    mi_cols: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
) -> u32 {
    txb_split_count_impl(trees, mi_rows, mi_cols, n_sb_cols, sb_mi, sb_size)
}

fn txb_split_count_impl(
    trees: &[SbTree],
    mi_rows: i32,
    mi_cols: i32,
    n_sb_cols: i32,
    sb_mi: i32,
    sb_size: usize,
) -> u32 {
    let mut n = 0u32;
    for (idx, tree) in trees.iter().enumerate() {
        let r = idx as i32 / n_sb_cols;
        let c = idx as i32 % n_sb_cols;
        count_tree(
            tree,
            r * sb_mi,
            c * sb_mi,
            sb_size,
            mi_rows,
            mi_cols,
            &mut n,
        );
    }
    n
}

/// One coded leaf's contribution: `mbmi->tx_size != max_txsize_rect_lookup
/// [bsize]` — **the inequality itself**, which is what BOTH of C's intra
/// increment sites write (`partition_search.c:516-517` in the
/// `tx_mode_search_type == TX_MODE_SELECT && !lossless && bsize > BLOCK_4X4`
/// arm, and `partition_search.c:554-555` in the `else` arm that covers every
/// other case). Neither site calls `tx_size_to_depth`.
///
/// **This used to be written as `tx_size_to_depth(..) != 0`, and that paraphrase
/// is not equivalent** (fixed 2026-09-03, zenavif#45). `tx_size_to_depth`
/// (`av1/encoder/block.h:1505`) walks `sub_tx_size_map` from
/// `max_txsize_rect_lookup[bsize]` down to `tx_size` and carries C's own
/// `assert(depth <= MAX_TX_DEPTH)` (`enums.h:180`, MAX_TX_DEPTH == 2). It is
/// only callable where the coded tx-size *symbol* exists — i.e. under
/// `TX_MODE_SELECT` on a non-lossless block, which is exactly the arm C guards
/// it with. A **coded-lossless** frame (`--cq-level 0` → `base_qindex == 0`)
/// has `tx_mode == ONLY_4X4` (`select_tx_mode`, `rdopt_utils.h:391-393`:
/// `if (cm->features.coded_lossless) return ONLY_4X4;`), so every winner is
/// `TX_4X4` while `max_txsize_rect_lookup[BLOCK_32X32] == TX_32X32` and
/// `[BLOCK_64X64] == TX_64X64` — depths 3 and 4, which trip the assert. C
/// never sees that pair because C takes the `else` arm and never walks.
fn count_leaf(n: &mut u32, w: &LeafWinner) {
    let max_tx = crate::tx_search::MAX_TXSIZE_RECT_LOOKUP[w.bsize];
    let smaller_tx = if w.is_inter && !w.skip_txfm {
        w.inter_tx_size.iter().any(|&tx| tx != max_tx)
    } else {
        w.tx_size != max_tx
    };
    if smaller_tx {
        *n += 1;
    }
}

/// Frame-bound-guarded partition walk, structurally mirroring
/// `crate::lf_search`'s `stamp_lf_tree` (same guards, same sub-block origins).
fn count_tree(
    tree: &SbTree,
    mi_row: i32,
    mi_col: i32,
    bsize: usize,
    mi_rows: i32,
    mi_cols: i32,
    n: &mut u32,
) {
    if mi_row >= mi_rows || mi_col >= mi_cols {
        return;
    }
    let hbs = (MI_SIZE_WIDE_B[bsize] / 2) as i32;
    let quarter = (MI_SIZE_WIDE_B[bsize] / 4) as i32;
    match tree {
        SbTree::Absent => {}
        SbTree::Leaf(w) => count_leaf(n, w),
        SbTree::Split(kids) => {
            let sub = crate::partition::split_subsize(bsize);
            for (i, child) in kids.iter().enumerate() {
                count_tree(
                    child,
                    mi_row + ((i as i32) >> 1) * hbs,
                    mi_col + ((i as i32) & 1) * hbs,
                    sub,
                    mi_rows,
                    mi_cols,
                    n,
                );
            }
        }
        SbTree::Horz(subs) => {
            count_leaf(n, &subs[0]);
            if mi_row + hbs < mi_rows {
                count_leaf(n, &subs[1]);
            }
        }
        SbTree::Vert(subs) => {
            count_leaf(n, &subs[0]);
            if mi_col + hbs < mi_cols {
                count_leaf(n, &subs[1]);
            }
        }
        SbTree::Horz4(subs) => {
            for (i, w) in subs.iter().enumerate() {
                if i > 0 && mi_row + (i as i32) * quarter >= mi_rows {
                    break;
                }
                count_leaf(
                    n,
                    w.as_ref().expect("in-frame 4-way strip carries a winner"),
                );
            }
        }
        SbTree::Vert4(subs) => {
            for (i, w) in subs.iter().enumerate() {
                if i > 0 && mi_col + (i as i32) * quarter >= mi_cols {
                    break;
                }
                count_leaf(
                    n,
                    w.as_ref().expect("in-frame 4-way strip carries a winner"),
                );
            }
        }
        // AB partitions are interior-only (`SbTree::HorzA` docs): all three
        // sub-blocks are always coded, no frame-bound gating.
        SbTree::HorzA(subs) | SbTree::HorzB(subs) | SbTree::VertA(subs) | SbTree::VertB(subs) => {
            subs.iter().for_each(|w| count_leaf(n, w))
        }
    }
}

/// `x->palette_pixels` (partition_search.c:438-440): the leaf's FULL block
/// area (`block_size_wide[bsize] * block_size_high[bsize]`, not the
/// crop-clipped part) whenever the winner coded a luma palette — counted on
/// the OUTPUT_ENABLED commit walk, which is what every trial-pass tree is.
/// Mirrors `count_tree`'s frame-bound guards so off-frame leaves are skipped
/// exactly as the pack walk skips them.
fn palette_pixel_tree(
    tree: &SbTree,
    mi_row: i32,
    mi_col: i32,
    bsize: usize,
    mi_rows: i32,
    mi_cols: i32,
    n: &mut u64,
) {
    fn palette_leaf(n: &mut u64, w: &LeafWinner) {
        if w.palette_y.is_some() {
            *n += (MI_SIZE_WIDE_B[w.bsize] * MI_SIZE_HIGH_B[w.bsize]) as u64 * 16;
        }
    }
    if mi_row >= mi_rows || mi_col >= mi_cols {
        return;
    }
    let hbs = (MI_SIZE_WIDE_B[bsize] / 2) as i32;
    let quarter = (MI_SIZE_WIDE_B[bsize] / 4) as i32;
    match tree {
        SbTree::Absent => {}
        SbTree::Leaf(w) => palette_leaf(n, w),
        SbTree::Split(kids) => {
            let sub = crate::partition::split_subsize(bsize);
            for (i, child) in kids.iter().enumerate() {
                palette_pixel_tree(
                    child,
                    mi_row + ((i as i32) >> 1) * hbs,
                    mi_col + ((i as i32) & 1) * hbs,
                    sub,
                    mi_rows,
                    mi_cols,
                    n,
                );
            }
        }
        SbTree::Horz(subs) => {
            palette_leaf(n, &subs[0]);
            if mi_row + hbs < mi_rows {
                palette_leaf(n, &subs[1]);
            }
        }
        SbTree::Vert(subs) => {
            palette_leaf(n, &subs[0]);
            if mi_col + hbs < mi_cols {
                palette_leaf(n, &subs[1]);
            }
        }
        SbTree::Horz4(subs) => {
            for (i, w) in subs.iter().enumerate() {
                if i > 0 && mi_row + (i as i32) * quarter >= mi_rows {
                    break;
                }
                palette_leaf(
                    n,
                    w.as_ref().expect("in-frame 4-way strip carries a winner"),
                );
            }
        }
        SbTree::Vert4(subs) => {
            for (i, w) in subs.iter().enumerate() {
                if i > 0 && mi_col + (i as i32) * quarter >= mi_cols {
                    break;
                }
                palette_leaf(
                    n,
                    w.as_ref().expect("in-frame 4-way strip carries a winner"),
                );
            }
        }
        SbTree::HorzA(subs) | SbTree::HorzB(subs) | SbTree::VertA(subs) | SbTree::VertB(subs) => {
            subs.iter().for_each(|w| palette_leaf(n, w))
        }
    }
}

/// `aom_calc_highbd_psnr`'s plane loop (aom_dsp/psnr.c:346-391): SSE over the
/// CROP region between two buffers at the same (stream) bit depth — the call
/// passes `bit_depth == in_bit_depth`, so `input_shift == 0` and a plain
/// squared-difference sum is exact.
fn scm_plane_sse(a: &[u16], b: &[u16], stride: usize, w: usize, h: usize) -> u64 {
    let mut sse = 0u64;
    for r in 0..h {
        for c in 0..w {
            let d = a[r * stride + c] as i64 - b[r * stride + c] as i64;
            sse += (d * d) as u64;
        }
    }
    sse
}

/// `aom_sse_to_psnr` (psnr.c:27-34): `10*log10(samples*peak^2/sse)` capped at
/// MAX_PSNR = 100 (and exactly 100 when `sse == 0`).
fn scm_sse_to_psnr(samples: f64, peak: f64, sse: f64) -> f64 {
    if sse > 0.0 {
        (10.0 * (samples * peak * peak / sse).log10()).min(100.0)
    } else {
        100.0
    }
}

/// Everything the two `av1_determine_sc_tools_with_encoding` passes share:
/// the frame-level state the main encode derives before its tile walk,
/// bundled so the trial driver reads as the C loop does.
struct ScmTrialInputs<'a> {
    cfg: &'a KeyFrameConfig,
    bd: u8,
    /// `cpi->source` after `av1_realloc_and_scale_if_required` — the
    /// BORDER-EXTENDED source planes at CODED dimensions.
    src_y: &'a [u16],
    src_u: &'a [u16],
    src_v: &'a [u16],
    stride: usize,
    /// Coded luma/chroma crop dims (`cm->width`/`height` + the uv crop).
    enc_w: usize,
    h: usize,
    enc_cw: usize,
    ch: usize,
    mi_rows: i32,
    mi_cols: i32,
    sb_mi: i32,
    sb_block: usize,
    tile_grid: &'a [(i32, i32, i32, i32, i32, i32)],
    /// The per-16x16 SSIM rdmult-scaling grid — source-derived, q-invariant,
    /// so both passes share the main encode's copy.
    ssim_scales: &'a Option<(Vec<f64>, i32, i32)>,
    enable_filter_intra: bool,
    /// `!p.prefix.disable_cdf_update` — `tools.cdf_update_mode != 0`.
    allow_update_cdf: bool,
    /// `color_config.separate_uv_delta_q` — read by the trial's
    /// `av1_set_quantizer` for the V-plane QM level.
    separate_uv_delta_q: bool,
    /// The detector's `is_screen_content_type` — C does not modify it during
    /// the trial (the flip happens in the post-pass-1 decision), so both
    /// passes see the original value.
    is_screen_content_type: bool,
    /// The DETECTOR's `allow_screen_content_tools`: the sf cascade ran before
    /// the trial (C's `av1_check_initial_width` precedes the encode loop), so
    /// the trial sf is built on the detector value and only the
    /// qindex-dependent arm re-runs at the trial q.
    detector_allow_sct: bool,
}

/// One pass of the trial loop (`set_encoding_params_for_screen_content` +
/// `av1_encode_frame`, encoder_utils.c:1193-1301): a fixed-32x32-partition
/// encode at `q_trial` with `allow_screen_content_tools` = `trial_allow_sct`,
/// IntraBC OFF in both passes (C's pass-1 re-enable is commented out,
/// encoder_utils.c:1210-1211). Returns `(sse_y, sse_u, sse_v,
/// palette_pixel_num)` — the all-plane SSE against the source and the pass's
/// accumulated `x->palette_pixels` (nonzero only in pass 1, where palette
/// candidates can win).
fn scm_trial_run_pass(
    inp: &ScmTrialInputs<'_>,
    trial_allow_sct: bool,
    sf_trial: &SpeedFeatures,
    real: &RealCosts,
    uv_lp: &UvLoopPolicy,
    pol: &crate::tx_search::TxTypeSearchPolicy,
    quants: &Quants,
    deq: &Dequants,
    qm_levels: Option<[usize; 3]>,
    q_trial: i32,
    trial_lossless: bool,
    deltaq: Option<crate::encode_sb::DeltaQFrameCtx<'_>>,
) -> (u64, u64, u64, u64, u64) {
    let cfg = inp.cfg;
    let tools = &cfg.tools;
    let quality = &cfg.quality;
    let rdmult = av1_compute_rd_mult_based_on_qindex(
        inp.bd,
        FrameUpdateType::Kf,
        q_trial,
        quality.tune.metric(),
        EncMode::Allintra,
    );
    let tune = crate::TuneKnobs {
        use_qm_dist_metric: quality.qm_dist_metric,
        iq_tuning: quality.tune != Tune::Psnr,
    };
    let rows_y = set_q_index(quants, deq, q_trial as usize, 0);
    let rows_u = set_q_index(quants, deq, q_trial as usize, 1);
    let rows_v = set_q_index(quants, deq, q_trial as usize, 2);
    let delta_q_present = deltaq.is_some();
    let delta_q_res = deltaq.as_ref().map_or(0, |d| d.delta_q_res);
    let mut env = SbEncodeEnv {
        stop: None,
        ref_frame: None,
        do_border_pad: false,
        sb_size: inp.sb_block,
        mi_rows: inp.mi_rows,
        mi_cols: inp.mi_cols,
        frame_width: inp.enc_w as i32,
        frame_height: inp.h as i32,
        tile_row_start: 0,
        tile_col_start: 0,
        tile_row_end: inp.mi_rows,
        tile_col_end: inp.mi_cols,
        monochrome: cfg.monochrome,
        ss_x: cfg.ss_x,
        ss_y: cfg.ss_y,
        bd: inp.bd,
        lossless: trial_lossless,
        reduced_tx_set_used: tools.reduced_tx_type_set,
        disable_edge_filter: !inp.enable_filter_intra,
        filter_type: 0,
        stride: inp.stride,
        src_y: inp.src_y,
        src_u: inp.src_u,
        src_v: inp.src_v,
        src_y_frame: inp.src_y,
        base_y: 0,
        base_uv: 0,
        rows_y: &rows_y,
        rows_u: &rows_u,
        rows_v: &rows_v,
        rdmult,
        ssim: inp
            .ssim_scales
            .as_ref()
            .map(|(factors, cols, _)| crate::encode_sb::SsimRdmult {
                factors,
                cols: *cols,
                pre_rdmult: rdmult,
                intra_modifier: 128,
            }),
        sharpness: quality.sharpness,
        enable_optimize_b: if trial_lossless {
            TrellisOptType::NoTrellisOpt
        } else {
            tools.trellis.opt()
        },
        use_chroma_trellis_rd_mult: true,
        coeff_costs_y: &real.coeff_costs_y,
        coeff_costs_uv: &real.coeff_costs_uv,
        txfm_partition_costs: [[0i32; 2]; 21],
        tx_type_costs: &real.tx_type_costs_y,
        qm_levels,
        tune,
        deltaq,
    };
    // Both trial passes code `allow_intrabc = 0` and never run the DV search
    // (encoder_utils.c:1200/:1210-1211) — `intrabc: None` and both intrabc
    // flags false.
    let pick_cfg = PickFrameCfg {
        fixed_partition_size: Some(crate::var_part::BLOCK_32X32),
        fs_sf: crate::partition_pick::FrameSizeSf {
            vbp: crate::var_part::VbpSf {
                force_large_partition_blocks_intra: sf_trial.force_large_partition_blocks_intra
                    != 0,
                var_part_split_threshold_shift: sf_trial.var_part_split_threshold_shift,
                allintra: true,
            },
            is_4k_or_larger: inp.enc_w.min(inp.h) >= 2160,
        },
        inter: None,
        intrabc: None,
        search_allow_intrabc: false,
        intra_tools: crate::partition_pick::IntraToolCfg {
            enable_diagonal_intra: tools.enable_diagonal_intra,
            enable_directional_intra: tools.enable_directional_intra,
            enable_smooth_intra: tools.enable_smooth_intra,
            enable_paeth_intra: tools.enable_paeth_intra,
            enable_angle_delta: tools.enable_angle_delta,
        },
        mode_costs: &real.mode_costs,
        tx_size_costs: &real.tx_size_costs,
        skip_costs: &real.skip_costs,
        tx_type_costs_y: &real.tx_type_costs_y,
        pol,
        uv_lp,
        intra_uv_mode_cost: &real.mode_costs.intra_uv_mode_cost,
        cfl_costs: &real.cfl_costs,
        partition_costs: &real.partition_costs,
        partition_cdfs: &real.partition_cdf,
        allintra: true,
        speed: cfg.cpu_used,
        qindex: q_trial,
        enable_filter_intra: inp.enable_filter_intra,
        enable_tx64: tools.enable_tx64,
        enable_rect_tx: tools.enable_rect_tx,
        intra_pruning_with_hog: sf_trial.intra_pruning_with_hog != 0,
        enable_rect_partitions: tools.enable_rect_partitions,
        less_rectangular_check_level: if cfg.cpu_used == 3 {
            if q_trial >= 170 { 1 } else { 2 }
        } else {
            sf_trial.less_rectangular_check_level
        },
        max_partition_size: sf_trial
            .default_max_partition_size
            .min(dim_to_bsize(tools.max_partition_size_px))
            .min(inp.sb_block),
        min_partition_size: sf_trial
            .default_min_partition_size
            .max(dim_to_bsize(tools.min_partition_size_px))
            .min(inp.sb_block),
        enable_1to4_partitions: tools.enable_1to4_partitions,
        enable_ab_partitions: tools.enable_ab_partitions,
        allow_screen_content_tools: trial_allow_sct,
        qm_levels,
        palette_costs: (trial_allow_sct && cfg.enable_palette).then_some(&real.palette_costs),
    };
    let trial_tx_select = !trial_lossless && tools.enable_tx_size_search;
    let pack_cfg = PackCfg {
        enable_filter_intra: inp.enable_filter_intra,
        tx_mode_is_select: trial_tx_select,
        signal_gate: q_trial > 0,
        allow_update_cdf: inp.allow_update_cdf,
        base_qindex: q_trial,
        delta_q_present,
        delta_q_res,
        allow_screen_content_tools: trial_allow_sct,
        allow_intrabc: false,
        search_allow_intrabc: false,
        search_tx_mode_is_select: trial_tx_select,
    };
    let mut recon_y = inp.src_y.to_vec();
    let mut recon_u = inp.src_u.to_vec();
    let mut recon_v = inp.src_v.to_vec();
    let mut palette_pixels = 0u64;
    let mut trial_bytes = 0u64;
    for &(r0, c0, r1, c1, n_tr, n_tc) in inp.tile_grid {
        env.tile_row_start = r0;
        env.tile_col_start = c0;
        env.tile_row_end = r1;
        env.tile_col_end = c1;
        let mut kf_tile = KfFrameContext::default_for_qindex(q_trial);
        let mut scratch = OdEcEnc::new();
        // The trial carries no stop token (C's loop has none either — the
        // trial is part of frame setup, not a cancellable encode).
        let t = crate::pack::pack_tile_pulse(
            &mut scratch,
            &env,
            &pick_cfg,
            &pack_cfg,
            &mut kf_tile,
            &mut recon_y,
            &mut recon_u,
            &mut recon_v,
            r0,
            c0,
            n_tr,
            n_tc,
            inp.sb_mi,
            inp.sb_block,
            None,
        )
        .expect("the SCM trial carries no stop token");
        trial_bytes += scratch.done().len() as u64;
        let (sb_r0, sb_c0) = (r0 / inp.sb_mi, c0 / inp.sb_mi);
        for (i, tree) in t.iter().enumerate() {
            let sb_r = sb_r0 + i as i32 / n_tc;
            let sb_c = sb_c0 + i as i32 % n_tc;
            palette_pixel_tree(
                tree,
                sb_r * inp.sb_mi,
                sb_c * inp.sb_mi,
                inp.sb_block,
                inp.mi_rows,
                inp.mi_cols,
                &mut palette_pixels,
            );
        }
    }
    let sse_y = scm_plane_sse(inp.src_y, &recon_y, inp.stride, inp.enc_w, inp.h);
    let (sse_u, sse_v) = if cfg.monochrome {
        (0, 0)
    } else {
        (
            scm_plane_sse(inp.src_u, &recon_u, inp.stride, inp.enc_cw, inp.ch),
            scm_plane_sse(inp.src_v, &recon_v, inp.stride, inp.enc_cw, inp.ch),
        )
    };
    (sse_y, sse_u, sse_v, palette_pixels, trial_bytes)
}

/// `av1_determine_sc_tools_with_encoding` (encoder_utils.c:1220-1316), the
/// zenaom-mode half: two quick fixed-32x32 trial encodes at
/// `q = max(q_orig, 244)` (q_orig when the frame is coded-lossless —
/// `is_lossless_requested`), pass 0 with screen-content tools off and pass 1
/// on, then `screen_content_tools_determination`'s decision (:1161-1188):
/// flip `allow_screen_content_tools` on when the trial satisfies C's v3.15
/// PSNR margin (`psnr_diff > 0.9` dB, or `psnr_diff / palette_ratio > 4` at
/// `palette_ratio >= 0.0001`, or `ratio_is_large_2`) **and** clears the
/// empirical rate-compensated guard (`psnr_diff - 6.0 * log2(b1 / b0) >= 0.05`
/// dB using coded tile bytes from both trial passes), restoring every original
/// detector flag on a negative decision. Callers gate on C's skip conditions
/// (encoder_utils.c:1235-1237) plus the zenaom nomination; `sct` enters as
/// the detector's decision and leaves as the FINAL decision the frame
/// header/search then use.
fn scm_trial_determine(inp: &ScmTrialInputs<'_>, sct: &mut ScreenContentDecision, qindex: i32) {
    let cfg = inp.cfg;
    let tools = &cfg.tools;
    let quality = &cfg.quality;
    // `is_lossless_requested` keeps the original q; everything else encodes
    // the trial at a high q for speed (encoder_utils.c:1252-1253).
    let q_trial = if cfg.cq_level == 0 {
        qindex
    } else {
        qindex.max(244)
    };
    // `av1_set_quantizer(cm, qm_minlevel, qm_maxlevel, q_trial, ...)` (:1289)
    // + `av1_init_quantizer` (:1295) — the quant tables at the trial q.
    let (qm_min, qm_max) = cfg.quality.qm.unwrap_or((4, 10));
    let qs_trial = aom_dsp::quant::av1_set_quantizer(
        qm_min,
        qm_max,
        q_trial,
        quality.chroma_deltaq,
        /*is_allintra=*/ true,
        quality.tune.quant_tuning(),
        cfg.ss_x as i32,
        cfg.ss_y as i32,
        inp.separate_uv_delta_q,
        /*delta_q_present=*/ false,
    );
    let trial_lossless = q_trial == 0
        && (
            qs_trial.y_dc_delta_q,
            qs_trial.u_dc_delta_q,
            qs_trial.u_ac_delta_q,
            qs_trial.v_dc_delta_q,
            qs_trial.v_ac_delta_q,
        ) == (0, 0, 0, 0, 0);
    let mut quants_trial = Quants::zeroed();
    let mut deq_trial = Dequants::zeroed();
    av1_build_quantizer(
        inp.bd,
        qs_trial.y_dc_delta_q,
        qs_trial.u_dc_delta_q,
        qs_trial.u_ac_delta_q,
        qs_trial.v_dc_delta_q,
        qs_trial.v_ac_delta_q,
        &mut quants_trial,
        &mut deq_trial,
        quality.sharpness,
    );
    let qm_levels_trial = cfg.quality.qm.is_some().then_some([
        qs_trial.qmatrix_level_y as usize,
        qs_trial.qmatrix_level_u as usize,
        qs_trial.qmatrix_level_v as usize,
    ]);
    // The trial sf: the main cascade already ran (detector allow_sct); the
    // loop re-runs ONLY `av1_set_speed_features_qindex_dependent` at the
    // trial q (:1293). The port's modelled qindex arms do not read
    // allow_screen_content_tools, so building the cascade once on the
    // detector value and re-applying at q_trial reproduces C.
    let mut sf_trial =
        SpeedFeatures::set_allintra(cfg.cpu_used, inp.detector_allow_sct, inp.bd > 8);
    sf_trial.apply_allintra_framesize_dependent(inp.enc_w, inp.h, cfg.cpu_used);
    sf_trial.apply_allintra_qindex_dependent(inp.enc_w, inp.h, q_trial, cfg.cpu_used);
    sf_trial.prune_tx_type_using_stats = if inp.enc_w.min(inp.h) >= 480 {
        if cfg.cpu_used >= 4 {
            2
        } else if cfg.cpu_used >= 2 {
            1
        } else {
            0
        }
    } else {
        0
    };
    // `default_for_qindex` selects the coeff-CDF band — the trial q's.
    let real_trial = derive_real_costs(
        &KfFrameContext::default_for_qindex(q_trial),
        inp.enable_filter_intra,
        None,
    );
    let tune = crate::TuneKnobs {
        use_qm_dist_metric: quality.qm_dist_metric,
        iq_tuning: quality.tune != Tune::Psnr,
    };
    let skip_trellis = !crate::encode_intra::is_trellis_used(tools.trellis.opt(), false);
    let mut pol = sf_trial
        .tx_type_search_policy(skip_trellis, quality.sharpness)
        .with_tune_knobs(tune);
    pol.enable_flip_idtx = tools.enable_flip_idtx;
    pol.use_intra_dct_only = tools.use_intra_dct_only;
    pol.use_default_intra_tx_type |= tools.use_intra_default_tx_only;
    pol.enable_tx_size_search = tools.enable_tx_size_search;
    let uv_lp = UvLoopPolicy {
        enable_diagonal_intra: tools.enable_diagonal_intra,
        enable_directional_intra: tools.enable_directional_intra,
        enable_smooth_intra: tools.enable_smooth_intra,
        enable_paeth_intra: tools.enable_paeth_intra,
        enable_cfl_intra: tools.enable_cfl_intra,
        enable_angle_delta: tools.enable_angle_delta,
        ..UvLoopPolicy::speed0_allintra()
    };
    // The trial's `delta_q_info` derives per encode_frame at the TRIAL q
    // (encodeframe.c:2313/:2341): `deltaq_mode != NO_DELTA_Q && q_trial > 0`,
    // with `delta_q_res` re-picked at q_trial (Variance-Boost's res is
    // q-dependent, :2308-2310) and the mode-3 wiener map rebuilt at q_trial.
    let weber_map_trial =
        (quality.deltaq_mode == DeltaQMode::PerceptualAi && q_trial > 0).then(|| {
            crate::allintra_vis::av1_set_mb_wiener_variance(
                inp.src_y,
                0,
                inp.stride,
                inp.mi_rows,
                inp.mi_cols,
                q_trial,
                inp.bd,
                &quants_trial,
                &deq_trial,
                inp.sb_block,
                inp.sb_mi,
                !tools.enable_intra_edge_filter,
            )
        });
    let deltaq_trial = (quality.deltaq_mode != DeltaQMode::Off && q_trial > 0).then(|| {
        crate::encode_sb::DeltaQFrameCtx {
            quants: &quants_trial,
            deq: &deq_trial,
            base_qindex: q_trial,
            delta_q_res: match quality.deltaq_mode {
                DeltaQMode::VarianceBoost => {
                    crate::allintra_vis::variance_boost_delta_q_res(q_trial)
                }
                _ => crate::allintra_vis::DELTA_Q_RES_PERCEPTUAL,
            },
            deltaq_strength: quality.deltaq_strength,
            perceptual_ai: weber_map_trial.as_ref(),
            perceptual_wavelet: (quality.deltaq_mode == DeltaQMode::Perceptual)
                .then_some(inp.is_screen_content_type),
            objective: None,
            objective_sb_rdmult: None,
            sb_mi: inp.sb_mi,
            delta_lf_present: quality.delta_lf,
            nonrd: false,
            custom_sb_qindex: None,
        }
    });
    let mut palette_pixel_num = 0u64;
    let mut psnr = [0.0f64; 2];
    let mut bytes = [0u64; 2];
    let peak = ((1i64 << inp.bd) - 1) as f64;
    let samples = (inp.enc_w * inp.h) as f64 + 2.0 * (inp.enc_cw * inp.ch) as f64;
    for pass in 0..2 {
        let trial_allow_sct = pass == 1;
        let (sse_y, sse_u, sse_v, pal_px, tbytes) = scm_trial_run_pass(
            inp,
            trial_allow_sct,
            &sf_trial,
            &real_trial,
            &uv_lp,
            &pol,
            &quants_trial,
            &deq_trial,
            qm_levels_trial,
            q_trial,
            trial_lossless,
            // Each pass is its own `av1_encode_frame` — clone the ctx (all
            // fields are Copy or shared refs).
            deltaq_trial
                .as_ref()
                .map(|d| crate::encode_sb::DeltaQFrameCtx {
                    perceptual_ai: d.perceptual_ai,
                    ..*d
                }),
        );
        // `screen_content_tools_determination` reads `cpi->palette_pixel_num`
        // reset per `av1_encode_frame` (encodeframe.c:2769) — only the LAST
        // pass's count is live at the decision.
        palette_pixel_num = pal_px;
        bytes[pass] = tbytes;
        psnr[pass] = scm_sse_to_psnr(samples, peak, (sse_y + sse_u + sse_v) as f64);
    }
    // `screen_content_tools_determination`'s pass-1 decision
    // (encoder_utils.c:1161-1188).
    let psnr_diff = psnr[1] - psnr[0];
    let palette_ratio = palette_pixel_num as f64 / (inp.h as f64 * inp.enc_w as f64);
    // libaom v3.15 (`577e360c9a`) added a third escape for frames where a
    // modest PSNR gain comes with a sizeable palette share.
    let ratio_is_large_2 =
        psnr_diff > 0.1 && palette_ratio >= 0.05 && psnr_diff / palette_ratio > 2.0;
    let c_psnr_win = psnr_diff > 0.9
        || (palette_ratio >= 0.0001 && psnr_diff / palette_ratio > 4.0)
        || ratio_is_large_2;
    // Empirical rate-aware RD guard: C's trial discards coded tile bytes and
    // flips solely on raw PSNR at q>=244. On flat anti-aliased illustrations,
    // unquantized palette entries spend extra trial bytes for modest YUV MSE
    // gain (negative iso-rate PSNR), regressing perceptual BD-rate. Compensate
    // trial PSNR empirically by 6.0 dB per trial-byte doubling (fit on disjoint
    // flat-illustration vs UI/text calibration images) and require >= +0.05 dB.
    const SCM_TRIAL_ISO_RATE_DB_PER_DOUBLING: f64 = 6.0;
    const SCM_TRIAL_MIN_ISO_PSNR_DIFF_DB: f64 = 0.05;
    let byte_ratio = bytes[1].max(1) as f64 / bytes[0].max(1) as f64;
    let iso_psnr_diff = psnr_diff - SCM_TRIAL_ISO_RATE_DB_PER_DOUBLING * byte_ratio.log2();
    let win = c_psnr_win && iso_psnr_diff >= SCM_TRIAL_MIN_ISO_PSNR_DIFF_DB;
    if aom_dsp::trace_on!(aom_dsp::trace::Trace::SctTrial) {
        aom_dsp::trace_out!(
            "[sct-trial] q={} psnr0={:.4} psnr1={:.4} diff={:.4} b0={} b1={} iso={:.4} pal_px={} ratio={:.5} win={}",
            q_trial,
            psnr[0],
            psnr[1],
            psnr_diff,
            bytes[0],
            bytes[1],
            iso_psnr_diff,
            palette_pixel_num,
            palette_ratio,
            win
        );
    }
    if win {
        // v3.15: `allow_intrabc = allow_intrabc_orig_decision || intrabc_used`.
        // `intrabc_used` is always 0 (neither pass searches IntraBC), so the
        // detector's own decision survives the flip — it is what `sct` already
        // holds, so only the tools bit and the content type change. (v3.14.1
        // assigned `intrabc_used` alone, forcing it off.)
        sct.allow_screen_content_tools = true;
        sct.is_screen_content_type = true;
    }
    // else: restore — `sct` still holds the detector's decision, which is
    // exactly what C restores.
}

fn wrap_obu(obu_type: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = write_obu_header(obu_type, false, obu_type != OBU_SEQUENCE_HEADER, 0);
    let size = uleb_encode(payload.len() as u64, 8).expect("OBU payload size fits a leb128 varint");
    out.extend_from_slice(&size);
    out.extend_from_slice(payload);
    out
}

/// The `OBU_TEMPORAL_DELIMITER` every temporal unit starts with — a zero-length
/// payload, so header byte + a single `0x00` leb128 size.
pub fn temporal_delimiter_obu() -> Vec<u8> {
    wrap_obu(OBU_TEMPORAL_DELIMITER, &[])
}

/// The sequence-header OBU (header byte + leb128 size + the written payload).
#[cfg(feature = "__internals")]
pub fn sequence_header_obu(seq: &SequenceHeaderObu) -> Vec<u8> {
    sequence_header_obu_impl(seq)
}

#[cfg(not(feature = "__internals"))]
pub(crate) fn sequence_header_obu(seq: &SequenceHeaderObu) -> Vec<u8> {
    sequence_header_obu_impl(seq)
}

fn sequence_header_obu_impl(seq: &SequenceHeaderObu) -> Vec<u8> {
    let mut wb = WriteBitBuffer::new();
    write_sequence_header_obu(&mut wb, seq);
    wrap_obu(OBU_SEQUENCE_HEADER, wb.bytes())
}

/// Encode ONE self-contained AV1 KEY frame: `TD OBU ++ sequence-header OBU ++
/// OBU_FRAME`, decodable by any conformant AV1 decoder, with **no C bootstrap
/// in the path**. See the module docs for what is derived and what is refused.
/// Caller-supplied ENCODE options, separate from [`KeyFrameConfig`] (which
/// describes the STREAM to produce) because these describe how the call may
/// behave rather than what it emits.
///
/// The decoder has carried a `DecodeConfig` — limits, allocation mode and a
/// cooperative stop token — since the zen hardening work; the encoder had
/// nothing. This is the first of those contracts. It is a struct rather than a
/// bare token argument so limits and an allocation mode can be added without
/// another entry point.
/// How the encode's dominant frame-sized allocation is obtained.
///
/// The decoder defaults to [`AllocMode::Fallible`] because it consumes UNTRUSTED
/// bytes and a crafted header must not be able to abort the process. An
/// encoder's input is the caller's own planes and configuration, so the hostile
/// case does not arise the same way — but a server encoding uploads at scale
/// still wants a recoverable error rather than an abort when the box is under
/// memory pressure, and that is not a property of the input at all.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AllocMode {
    /// Pre-flight the dominant allocation with a fallible reservation and
    /// return [`KeyFrameError::AllocFailed`] instead of aborting. The
    /// **default**, matching the decoder.
    #[default]
    Fallible,
    /// Allocate directly, aborting on OOM. Opt in for a trusted or benchmark
    /// caller that wants no pre-flight at all.
    Infallible,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
/// Caller-supplied resource caps, checked before any allocation (see [`EncodeConfig::limits`]). `Default` = no caps.
pub struct EncodeLimits {
    /// Maximum `width * height`. `None` -> unbounded.
    pub max_pixels: Option<u64>,
    /// Maximum frame width in pixels. `None` -> unbounded.
    pub max_width: Option<u32>,
    /// Maximum frame height in pixels. `None` -> unbounded.
    pub max_height: Option<u32>,
    /// Maximum peak heap the encode may be ESTIMATED to need
    /// ([`KeyFrameConfig::estimate`]). `None` -> unbounded.
    ///
    /// Checked against the estimate, not against a running total: the point is
    /// to refuse BEFORE committing, which is what a router needs. It is
    /// therefore conservative in the caller's favour — a configuration whose
    /// estimate exceeds the cap might have fitted.
    pub max_memory_bytes: Option<u64>,
}

impl EncodeLimits {
    /// Every field unset — no caps. Same as [`EncodeLimits::default`].
    pub const fn new() -> Self {
        EncodeLimits {
            max_pixels: None,
            max_width: None,
            max_height: None,
            max_memory_bytes: None,
        }
    }

    /// Cap `width * height` (builder style).
    pub const fn with_max_pixels(mut self, max: u64) -> Self {
        self.max_pixels = Some(max);
        self
    }

    /// Cap frame width in pixels (builder style).
    pub const fn with_max_width(mut self, max: u32) -> Self {
        self.max_width = Some(max);
        self
    }

    /// Cap frame height in pixels (builder style).
    pub const fn with_max_height(mut self, max: u32) -> Self {
        self.max_height = Some(max);
        self
    }

    /// Cap the estimated peak heap (builder style).
    pub const fn with_max_memory_bytes(mut self, max: u64) -> Self {
        self.max_memory_bytes = Some(max);
        self
    }
}

#[derive(Default, Clone, Copy)]
#[non_exhaustive]
/// Per-call encode policy: resource limits, allocation mode and an optional cooperative stop token. `Default` = no caps, fallible allocation, never cancels. See [`encode_key_frame_with`].
pub struct EncodeConfig<'a> {
    /// Caller-supplied resource caps, refused BEFORE any allocation. Default:
    /// no caps — this shell has never had an implicit ceiling and adding one
    /// silently would change what existing callers can encode.
    pub limits: EncodeLimits,
    /// How the dominant frame-sized allocation is obtained ([`AllocMode`]).
    pub alloc: AllocMode,
    /// Optional cooperative stop token ([`enough::Stop`]). `None` (the default)
    /// never cancels. [`Deadline`] is the ready-made wall-clock token.
    ///
    /// **Where it is polled:** once per SUPERBLOCK of each tile's search, and
    /// once per superblock row of the phase-2 repack (plus once per tile before
    /// it). A between-superblock poll only *reads* the token, so it cannot
    /// alter a coded bit — the cadence is purely a bound on how much work a
    /// cancellation can strand.
    ///
    /// **Why this exists:** with screen-content tools on, the IntraBC DV search
    /// runs ~80 s on a single 1080p screenshot at `--cpu-used 6` against ~1 s
    /// for the oracle, and a `--cpu-used 4` cell has been observed not
    /// finishing in 40 minutes. Before this there was no way to say "stop".
    pub stop: Option<&'a dyn enough::Stop>,
    /// Optional cooperative cancellation + progress pulse ([`how_far::Pulse`]),
    /// a strict superset of [`enough::Stop`]. Attach one with
    /// [`EncodeConfig::with_pulse`]. When both `pulse` and `stop` are set,
    /// both stop policies are checked (via [`how_far::WithStop`]) and progress
    /// reports flow to `pulse`.
    pub pulse: Option<&'a dyn how_far::Pulse>,
}

impl<'a> EncodeConfig<'a> {
    /// The default: no cancellation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a cooperative stop token (builder style). For the common "bound
    /// the encode's wall-clock time" case, [`Deadline`] is a ready-made token —
    /// no need to implement [`enough::Stop`] by hand:
    ///
    /// ```
    /// # use std::time::Duration;
    /// # use aom_encode::key_frame::{Deadline, EncodeConfig};
    /// let deadline = Deadline::after(Duration::from_secs(30));
    /// let opts = EncodeConfig::new().with_stop(&deadline);
    /// ```
    pub fn with_stop(mut self, stop: &'a dyn enough::Stop) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Attach a cooperative [`how_far::Pulse`] for both cancellation and
    /// weighted progress reporting (a strict superset of [`Self::with_stop`]).
    pub fn with_pulse(mut self, pulse: &'a dyn how_far::Pulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    /// Resolve the configured `pulse` and/or `stop` into a single borrowed,
    /// latched `Option<&dyn how_far::Pulse>` without heap allocation, passing
    /// `None` when neither can stop or report.
    pub(crate) fn with_resolved_pulse<R>(
        &self,
        f: impl FnOnce(Option<&dyn how_far::Pulse>) -> R,
    ) -> R {
        use how_far::prelude::*;
        match (self.pulse, self.stop) {
            (Some(pulse), Some(stop)) => {
                let combined = how_far::WithStop::borrowed(pulse, stop);
                crate::with_latched_pulse(Some(&combined), f)
            }
            (Some(pulse), None) => crate::with_latched_pulse(pulse.live(), f),
            (None, Some(stop)) => {
                if stop.may_stop() {
                    let wrapped = how_far::StopOnly::borrowed(stop);
                    crate::with_latched_pulse(Some(&wrapped), f)
                } else {
                    f(None)
                }
            }
            (None, None) => f(None),
        }
    }

    /// Attach resource caps (builder style).
    pub fn with_limits(mut self, limits: EncodeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Choose the allocation mode (builder style).
    pub fn with_alloc(mut self, alloc: AllocMode) -> Self {
        self.alloc = alloc;
        self
    }

    pub(crate) fn check_memory(&self, actual: u64) -> Result<(), KeyFrameError> {
        if let Some(max) = self.limits.max_memory_bytes
            && actual > max
        {
            return Err(KeyFrameError::LimitExceeded {
                what: "memory_bytes",
                actual,
                max,
            });
        }
        Ok(())
    }

    pub(crate) fn check_stop(&self) -> Result<(), KeyFrameError> {
        self.with_resolved_pulse(|pulse| {
            pulse.map_or(Ok(()), |p| p.check().map_err(KeyFrameError::Cancelled))
        })
    }

    /// Pre-flight the dominant allocation under [`AllocMode::Fallible`].
    ///
    /// **Scope, stated rather than implied:** this reserves and releases ONE
    /// block the size of [`KeyFrameConfig::estimate`], immediately before the
    /// encode allocates for real. It does NOT make every internal allocation
    /// fallible — that would mean threading a fallible allocator through the
    /// whole search, which is a different and much larger change. What it buys
    /// is that the common failure (a frame too large for the memory available
    /// right now) is a returned error rather than an abort. The residual is the
    /// same TOCTOU window the decoder's equivalent documents, plus any smaller
    /// allocation that fails on its own.
    pub(crate) fn check_alloc_budget(&self, bytes: u64) -> Result<(), KeyFrameError> {
        if self.alloc == AllocMode::Infallible {
            return Ok(());
        }
        let n = usize::try_from(bytes).unwrap_or(usize::MAX);
        let mut probe: Vec<u8> = Vec::new();
        if probe.try_reserve_exact(n).is_err() {
            return Err(KeyFrameError::AllocFailed { bytes: n });
        }
        Ok(())
    }
}

impl core::fmt::Debug for EncodeConfig<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("EncodeConfig")
            .field("limits", &self.limits)
            .field("alloc", &self.alloc)
            .field("stop", &self.stop.map(|_| "Some(<dyn Stop>)"))
            .field("pulse", &self.pulse.map(|_| "Some(<dyn Pulse>)"))
            .finish()
    }
}

/// A ready-made [`enough::Stop`] that fires once a wall-clock deadline has
/// passed — the DoS/timeout half of [`EncodeConfig::stop`]. An encode whose
/// deadline lapses returns [`KeyFrameError::Cancelled`] with
/// [`enough::StopReason::TimedOut`], so a caller can tell "took too long" from
/// "explicitly cancelled" (`StopReason::is_timed_out`).
///
/// The poll cadence is once per superblock of each tile's search and once per
/// superblock row of the phase-2 repack, so the *effective* bound is
/// `deadline + worst single-superblock cost` — the residual a cooperative
/// token cannot shave without reaching into per-block loops.
///
/// ```
/// # use std::time::Duration;
/// # use aom_encode::key_frame::Deadline;
/// // Bound an encode at ~30 s of wall clock.
/// let stop = Deadline::after(Duration::from_secs(30));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deadline(std::time::Instant);

impl Deadline {
    /// A deadline `dur` from now.
    pub fn after(dur: std::time::Duration) -> Self {
        Self(std::time::Instant::now() + dur)
    }

    /// A deadline at an absolute instant.
    pub fn at(deadline: std::time::Instant) -> Self {
        Self(deadline)
    }
}

impl enough::Stop for Deadline {
    fn check(&self) -> Result<(), enough::StopReason> {
        if std::time::Instant::now() >= self.0 {
            Err(enough::StopReason::TimedOut)
        } else {
            Ok(())
        }
    }
}

fn finish_opt_stage<T, E: enough::AsStopReason>(
    res: Result<T, E>,
    stage: Option<how_far::Stage<'_, '_>>,
) -> Result<T, E> {
    use how_far::prelude::*;
    match stage {
        Some(s) => res.finish_phase(s),
        None => res,
    }
}

/// Encode one ALLINTRA KEY frame with the default [`EncodeConfig`].
///
/// Returns the complete temporal unit (temporal delimiter + sequence header +
/// `OBU_FRAME`), bit-exact with libaom v3.14.1's `aomenc` for the same
/// configuration wherever the documented gates hold. A configuration outside the
/// supported envelope is refused by name through [`KeyFrameError`] before any
/// frame-sized allocation; see [`KeyFrameConfig::validate_configuration`].
pub fn encode_key_frame(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
) -> Result<Vec<u8>, KeyFrameError> {
    encode_key_frame_with(planes, cfg, &EncodeConfig::new())
}

/// [`encode_key_frame`] with caller-supplied [`EncodeConfig`] — currently the
/// cooperative stop token. `EncodeConfig::default()` is byte-identical to
/// [`encode_key_frame`]: a `None` token is never polled.
pub fn encode_key_frame_with(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
) -> Result<Vec<u8>, KeyFrameError> {
    cfg.validate_configuration()?;
    encode_key_frame_impl(
        planes,
        cfg,
        opts,
        derive_sequence_header(cfg),
        None,
        false,
        None,
        None,
    )
    .map(|frame| frame.unit)
}

/// [`encode_key_frame`] returning a source-located error ([`whereat::At`]).
pub fn encode_key_frame_at(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
) -> Result<Vec<u8>, whereat::At<KeyFrameError>> {
    encode_key_frame_with_at(planes, cfg, &EncodeConfig::new())
}

/// [`encode_key_frame_with`] returning a source-located error ([`whereat::At`]).
pub fn encode_key_frame_with_at(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
) -> Result<Vec<u8>, whereat::At<KeyFrameError>> {
    encode_key_frame_with(planes, cfg, opts).map_err(|err| whereat::at!(err))
}

/// Encode the first temporal unit of the low-delay GOOD differential fixture.
#[cfg(feature = "__internals")]
pub fn encode_lowdelay_good_key_frame(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    fps: f64,
    low_complexity_decode: bool,
) -> Result<Vec<u8>, KeyFrameError> {
    encode_lowdelay_good_key_frame_impl(
        planes,
        cfg,
        opts,
        fps,
        low_complexity_decode,
        false,
        false,
        false,
        None,
        None,
    )
    .map(|frame| frame.unit)
}

/// Snapshot of post-loopfilter, pre-CDEF-refine state from a completed Tier-2
/// encode pass so a subsequent Tier-3 post-filter polish pass skips Phase 1
/// (partition/mode/tx/quant search), loop-filter search/apply, stock CDEF
/// search, and (when CDEF is unchanged) stock LR search — producing a
/// bit-identical bitstream to an unfused encode pass.
#[cfg(feature = "zenpsy")]
pub(crate) struct PostFilterCheckpoint {
    trees: Vec<SbTree>,
    recon_y: Vec<u16>,
    recon_u: Vec<u16>,
    recon_v: Vec<u16>,
    deblocked_y: Vec<u16>,
    deblocked_u: Vec<u16>,
    deblocked_v: Vec<u16>,
    mi_grid: Vec<aom_dsp::loopfilter::frame::LfMi>,
    p_pre_cdef: FrameHeaderObu,
    cdef_res: Option<crate::pickcdef::CdefSearchResult>,
    lr_outcome: Option<aom_dsp::restore::pick::LrSearchOutcome>,
    qindex: i32,
    rdmult: i32,
}

/// Internal perceptual-RDO override hooks threaded into `encode_key_frame_body`.
/// Strictly `None` on every default / C-parity entry point (zero overhead,
/// 100% bit-identical to libaom).
#[cfg(feature = "zenpsy")]
pub(crate) struct KeyFramePsyOverride<'a> {
    pub(crate) base_qindex: Option<i32>,
    /// Per-16x16 `rdmult` multiplier grid `(factors, num_cols, num_rows)` folded
    /// at every partition node and leaf via `SsimRdmult`.
    pub(crate) rdmult_factors_16x16: Option<(&'a [f64], i32, i32)>,
    /// Optional per-SB qindex override `(grid, delta_q_res)`.
    pub(crate) sb_qindex: Option<(&'a [i32], i32)>,
    /// Optional Tier-3 post-filter refiner (CDEF + loop restoration) invoked
    /// after stock CDEF/LR search and before header stamping / filter application.
    pub(crate) filter_refiner: Option<&'a mut dyn crate::psy_rdo::PostFilterRdoRefiner>,
    pub(crate) cdef_blocks_changed: usize,
    pub(crate) lr_units_changed: usize,
    /// When true, capture a [`PostFilterCheckpoint`] after loop filtering and
    /// stock CDEF/LR search so Tier 3 can fuse onto this pass without re-running
    /// Phase 1.
    pub(crate) save_checkpoint: bool,
    /// Output slot populated when `save_checkpoint` was requested.
    pub(crate) checkpoint_out: Option<PostFilterCheckpoint>,
    /// Optional checkpoint from a winning Tier-2 pass to resume directly at
    /// post-filter refinement (skipping Phase 1, loop-filter, and stock CDEF).
    pub(crate) resume_checkpoint: Option<PostFilterCheckpoint>,
    /// When resuming from a checkpoint whose bitstream is already cached by the
    /// caller, skip Phase-2 repack and reference reconstruction if neither CDEF
    /// nor LR changes any block/unit (returning empty `unit` and `reference: None`).
    pub(crate) skip_pack_if_unchanged: bool,
}

#[cfg(feature = "zenpsy")]
pub(crate) fn psy_validate_preflight(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    extra_mem_bytes: u64,
) -> Result<(), KeyFrameError> {
    cfg.validate_configuration()?;
    if cfg.superres_denom != 0 {
        return Err(KeyFrameError::Unsupported(
            "superres is not supported with perceptual RDO",
        ));
    }
    if cfg.sb_size_128 {
        return Err(KeyFrameError::Unsupported(
            "128x128 superblocks are not supported with perceptual RDO",
        ));
    }
    cfg.check_limits(&opts.limits)?;
    opts.check_alloc_budget(
        cfg.estimate()
            .peak_memory_bytes
            .saturating_add(extra_mem_bytes),
    )?;
    validate_planes(planes, cfg)?;
    Ok(())
}

#[cfg(feature = "zenpsy")]
pub(crate) fn encode_key_frame_with_psy_override(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    keep_reference: bool,
    psy: Option<&mut KeyFramePsyOverride<'_>>,
) -> Result<EncodedKeyFrame, KeyFrameError> {
    cfg.validate_configuration()?;
    let seq = derive_sequence_header(cfg);
    opts.with_resolved_pulse(|resolved_pulse| {
        encode_key_frame_body(
            planes,
            cfg,
            opts,
            seq,
            None,
            keep_reference,
            None,
            None,
            resolved_pulse,
            psy,
        )
    })
}

pub(crate) struct EncodedKeyFrame {
    pub(crate) unit: Vec<u8>,
    pub(crate) reference: Option<(FrameHeaderObu, crate::inter_frame::RefFrame)>,
    pub(crate) context: Option<crate::inter_frame::PFrameContext>,
}

pub(crate) fn encode_lowdelay_good_key_frame_impl(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    fps: f64,
    low_complexity_decode: bool,
    keep_reference: bool,
    enable_reference_mvs: bool,
    enable_warped_motion: bool,
    tpl: Option<(&crate::tpl_model::TplParams, i32, i32)>,
    unfiltered_luma: Option<&[u16]>,
) -> Result<EncodedKeyFrame, KeyFrameError> {
    if cfg.usage != 0 || !(0..=3).contains(&cfg.cpu_used) {
        return Err(KeyFrameError::Unsupported(
            "low-delay key frame requires GOOD speed 0 through 3",
        ));
    }
    cfg.validate_frame_parameters()?;
    if keep_reference && cfg.superres_denom != 0 {
        return Err(KeyFrameError::Unsupported("scaled video references"));
    }
    let low_complexity_decode = crate::low_complexity_decode::LowComplexityDecode::for_encoder(
        low_complexity_decode,
        EncMode::Good,
        cfg.cpu_used,
        cfg.width,
        cfg.height,
        cfg.quality.sharpness as u8,
    )
    .and_then(|mode| {
        mode.for_frame(
            cfg.coded_width(),
            cfg.height,
            crate::ref_gop::FrameType::Key,
            FrameUpdateType::Kf,
            1,
        )
        .hd
    });
    let mut seq = crate::inter_frame::derive_lowdelay_video_sequence_header(cfg, fps);
    seq.seq_header.enable_ref_frame_mvs = enable_reference_mvs;
    seq.seq_header.enable_warped_motion = enable_warped_motion;
    encode_key_frame_impl(
        planes,
        cfg,
        opts,
        seq,
        low_complexity_decode,
        keep_reference,
        tpl,
        unfiltered_luma,
    )
}

pub(crate) fn validate_planes(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
) -> Result<(), KeyFrameError> {
    validate_plane_layout(planes, cfg)?;
    let max = ((1u32 << cfg.bit_depth) - 1) as u16;
    let check = |plane, samples: &[u16]| {
        if let Some(&got) = samples.iter().find(|&&sample| sample > max) {
            return Err(KeyFrameError::SampleRange { plane, max, got });
        }
        Ok(())
    };
    if planes.has_strides() {
        for (plane, (data, width, height, stride)) in planes
            .layout(cfg)
            .into_iter()
            .take(cfg.num_planes())
            .enumerate()
        {
            for row in 0..height {
                let start = row * stride;
                check(plane, &data[start..start + width])?;
            }
        }
    } else {
        for (plane, data) in [planes.y, planes.u, planes.v]
            .into_iter()
            .take(cfg.num_planes())
            .enumerate()
        {
            check(plane, data)?;
        }
    }
    Ok(())
}

pub(crate) fn validate_plane_layout(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
) -> Result<(), KeyFrameError> {
    for (plane, (data, width, height, stride)) in planes
        .layout(cfg)
        .into_iter()
        .take(cfg.num_planes())
        .enumerate()
    {
        if stride < width {
            return Err(KeyFrameError::PlaneStride {
                plane,
                width,
                stride,
            });
        }
        let expected = if width == 0 || height == 0 {
            Some(0)
        } else {
            height
                .checked_sub(1)
                .and_then(|last| stride.checked_mul(last))
                .and_then(|start| start.checked_add(width))
        };
        let valid = expected.is_some_and(|size| {
            if planes.has_strides() {
                data.len() >= size
            } else {
                data.len() == size
            }
        });
        if !valid {
            return Err(KeyFrameError::PlaneSize {
                plane,
                expected: expected.unwrap_or(usize::MAX),
                got: data.len(),
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_key_frame_impl(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    seq: SequenceHeaderObu,
    low_complexity_decode: Option<crate::low_complexity_decode::HdOverrides>,
    keep_reference: bool,
    tpl: Option<(&crate::tpl_model::TplParams, i32, i32)>,
    unfiltered_luma: Option<&[u16]>,
) -> Result<EncodedKeyFrame, KeyFrameError> {
    // Polls inside the encode go through ONE latch so a fire-once token
    // (budget style: `Err` once, then `Ok` again) cancels deterministically
    // instead of producing a silently truncated bitstream, while preserving
    // the exact first `StopReason`. `None` stays `None` — byte-inert for
    // non-stop/non-reporting callers.
    opts.with_resolved_pulse(|resolved_pulse| {
        encode_key_frame_body(
            planes,
            cfg,
            opts,
            seq,
            low_complexity_decode,
            keep_reference,
            tpl,
            unfiltered_luma,
            resolved_pulse,
            #[cfg(feature = "zenpsy")]
            None,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_key_frame_body(
    planes: KeyFramePlanes<'_>,
    cfg: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
    seq: SequenceHeaderObu,
    low_complexity_decode: Option<crate::low_complexity_decode::HdOverrides>,
    keep_reference: bool,
    tpl: Option<(&crate::tpl_model::TplParams, i32, i32)>,
    unfiltered_luma: Option<&[u16]>,
    pulse: Option<&dyn how_far::Pulse>,
    #[cfg(feature = "zenpsy")] mut psy: Option<&mut KeyFramePsyOverride<'_>>,
) -> Result<EncodedKeyFrame, KeyFrameError> {
    cfg.check_limits(&opts.limits)?;
    opts.check_alloc_budget(cfg.estimate().peak_memory_bytes)?;
    validate_planes(planes, cfg)?;
    let (w, h) = (cfg.width, cfg.height);
    let (cw, ch) = cfg.chroma_dims();
    // ---- headers ---------------------------------------------------------
    let allintra = cfg.usage == 2;
    let mib_size_log2 = if cfg.sb_size_128 { 5u32 } else { 4u32 }; // SB128 / SB64
    let bd = cfg.bit_depth;
    let tools = &cfg.tools;
    let quality = &cfg.quality;
    // Superres: the frame is CODED at `coded_w` luma columns (horizontal-only
    // downscale, `av1_superres_downscale`) and signalled at `w`; every
    // per-frame quantity below — mi grid, tiles, superblocks, the loop
    // filter's crop — follows the CODED width. Validation has already refused
    // superres with either post-filter on.
    let superres = cfg.superres_denom != 0;
    let enc_w = cfg.coded_width();
    let enc_cw = if cfg.monochrome {
        0
    } else {
        (enc_w + cfg.ss_x) >> cfg.ss_x
    };
    let mi_cols = mi_dim(enc_w as i32);
    let mi_rows = mi_dim(h as i32);
    // The SAME derivation `validate_configuration` ran (and refused on) above.
    let tile_info = cfg.derive_tiles()?;
    let tiles_log2 = tile_info.log2_cols + tile_info.log2_rows;
    let n_tile_rows = tile_info.rows;
    let n_tile_cols = tile_info.cols;

    // ---- source planes: SB-aligned, border-extended (the harness recipe) --
    let sb_mi = if cfg.sb_size_128 { SB_MI_128 } else { SB_MI_64 };
    let sb_px = (sb_mi * 4) as usize;
    let n_sb_x = ((mi_cols + sb_mi - 1) / sb_mi).max(1);
    let n_sb_y = ((mi_rows + sb_mi - 1) / sb_mi).max(1);
    let sb_px_w = n_sb_x as usize * sb_px;
    let sb_px_h = n_sb_y as usize * sb_px;
    let (stride, buf_h) = (320.max(sb_px_w + 4), (sb_px_h + 4).max(h + 4));
    // The SAME derivation `KeyFrameConfig::padded_plane_geometry` exposes, so
    // `estimate()` cannot drift from what is actually allocated. (Under
    // superres the coded frame is narrower than the estimate's, which keeps
    // the estimate an upper bound.)
    debug_assert!(
        superres || (stride, buf_h) == cfg.padded_plane_geometry(),
        "padded_plane_geometry must equal the allocation it describes"
    );
    let extend_plane = |dst: &mut [u16], pw: usize, ph: usize| {
        for r in 0..ph {
            let edge = dst[r * stride + pw - 1];
            for col in pw..stride {
                dst[r * stride + col] = edge;
            }
        }
        for r in ph..buf_h {
            dst.copy_within((ph - 1) * stride..ph * stride, r * stride);
        }
    };
    // `av1_superres_downscale`: libaom's optimized 8-bit scaler is
    // all-planes-or-none (`av1_has_optimized_scaler` on every plane), else the
    // non-normative `resize_plane`; bd10/12 always take `highbd_resize_plane`.
    let packed;
    let planes = if superres && planes.has_strides() {
        packed = planes.packed(cfg, opts, cfg.estimate().peak_memory_bytes)?;
        packed.as_planes(cfg)
    } else {
        planes
    };
    let ds_y: Vec<u16>;
    let ds_u: Vec<u16>;
    let ds_v: Vec<u16>;
    let (source_y, source_u, source_v): (&[u16], &[u16], &[u16]) = if superres {
        let use_opt = bd == 8
            && crate::resize::has_optimized_scaler(w as i32, h as i32, enc_w as i32, h as i32)
            && (cfg.monochrome
                || crate::resize::has_optimized_scaler(
                    cw as i32,
                    ch as i32,
                    enc_cw as i32,
                    ch as i32,
                ));
        ds_y = superres_downscale_plane(planes.y, w, h, enc_w, bd, use_opt);
        if cfg.monochrome {
            ds_u = Vec::new();
            ds_v = Vec::new();
        } else {
            ds_u = superres_downscale_plane(planes.u, cw, ch, enc_cw, bd, use_opt);
            ds_v = superres_downscale_plane(planes.v, cw, ch, enc_cw, bd, use_opt);
        }
        (&ds_y, &ds_u, &ds_v)
    } else {
        (planes.y, planes.u, planes.v)
    };
    let [y_pitch, u_pitch, v_pitch] = if superres {
        [enc_w, enc_cw, enc_cw]
    } else {
        planes.strides.unwrap_or([w, cw, cw])
    };
    let mut src_y = vec![0u16; stride * buf_h];
    for r in 0..h {
        src_y[r * stride..r * stride + enc_w]
            .copy_from_slice(&source_y[r * y_pitch..r * y_pitch + enc_w]);
    }
    extend_plane(&mut src_y, enc_w, h);
    let mut src_u = vec![0u16; stride * buf_h];
    let mut src_v = vec![0u16; stride * buf_h];
    if !cfg.monochrome {
        for r in 0..ch {
            src_u[r * stride..r * stride + enc_cw]
                .copy_from_slice(&source_u[r * u_pitch..r * u_pitch + enc_cw]);
            src_v[r * stride..r * stride + enc_cw]
                .copy_from_slice(&source_v[r * v_pitch..r * v_pitch + enc_cw]);
        }
        extend_plane(&mut src_u, enc_cw, ch);
        extend_plane(&mut src_v, enc_cw, ch);
    }

    // ---- screen-content decision (av1_set_screen_content_options) ---------
    // `force_screen_content_tools == SELECT` and no `--tune-content=screen`, so
    // the decision is the detector's — EXCEPT under
    // `rt_sf.use_nonrd_pick_mode && !rt_sf.hybrid_intra_pickmode` (allintra
    // speed 9), where C skips both estimators and sets the flags to 0
    // (encoder.c:2466-2470, KB-41 root #13). The detector needs
    // `screen_detection_mode2_fast_detection` (allintra speed >= 3), so the
    // speed features are built first — with `allow_screen_content_tools = false`
    // for this probe, since none of the three fields read here depends on it.
    //
    // `width`/`height` are C's `unfiltered_source->y_width`/`y_height` — the
    // 8-ALIGNED dimensions, not the crop (see the function's docs; passing the
    // crop mis-decides borderline frames). The estimator reads
    // `cpi->unfiltered_source` (encoder.c:2045), the ORIGINAL frame — it runs
    // in `av1_encode_strategy` (encode_strategy.c:1720), before the superres
    // downscale — so under superres it is fed the full-width source.
    let speed = cfg.cpu_used;
    let sf_probe = SpeedFeatures::set_allintra(speed, false, bd > 8);
    let (det_src, det_stride) = if let Some(original) = unfiltered_luma {
        (original, w)
    } else if superres {
        (planes.y, w)
    } else {
        (src_y.as_slice(), stride)
    };
    let det_w = (w + 7) & !7;
    let det_h = (h + 7) & !7;
    let mut sct = if sf_probe.use_nonrd_pick_mode && sf_probe.hybrid_intra_pickmode == 0 {
        ScreenContentDecision::detection_disabled()
    } else if !allintra {
        crate::screen_detect::estimate_screen_content_standard_cropped(
            det_src, det_stride, w, h, det_w, det_h, bd,
        )
    } else {
        crate::screen_detect::estimate_screen_content_antialiasing_aware_cropped(
            det_src,
            0,
            det_stride,
            w,
            h,
            det_w,
            det_h,
            bd,
            sf_probe.screen_detection_mode2_fast_detection,
        )
    };
    // `allow_intrabc` is read by the decoder only when `UpscaledWidth ==
    // FrameWidth` (AV1 5.9.2); libaom clears it under superres
    // (encoder.c:2488), so the SEARCH-time decision is 0 as well.
    if superres {
        sct.allow_intrabc = false;
    }

    if aom_dsp::trace_on!(aom_dsp::trace::Trace::Sct) {
        aom_dsp::trace_out!(
            "[sct-port] allow={} ibc={} sctype={} palette={} intrabc={} photo={}",
            sct.allow_screen_content_tools,
            sct.allow_intrabc,
            sct.is_screen_content_type,
            sct.count_palette,
            sct.count_intrabc,
            sct.count_photo
        );
    }

    // Hoisted ahead of the zenaom trial (below), which walks the same tile
    // grid and shares the same SSIM scaling grid. `sb_block`/`tile_grid` are
    // pure derivations of cfg + tile_info; `ssim_scales` is source-derived
    // and q-invariant.
    let sb_block = if cfg.sb_size_128 {
        SB_BLOCK_128
    } else {
        SB_BLOCK_64
    };
    let tile_grid: Vec<(i32, i32, i32, i32, i32, i32)> = (0..n_tile_rows)
        .flat_map(|trow| {
            let ti = &tile_info;
            (0..n_tile_cols).map(move |tcol| {
                let r0 = ti.row_start_sb[trow] << mib_size_log2;
                let r1 = (ti.row_start_sb[trow + 1] << mib_size_log2).min(mi_rows);
                let c0 = ti.col_start_sb[tcol] << mib_size_log2;
                let c1 = (ti.col_start_sb[tcol + 1] << mib_size_log2).min(mi_cols);
                (
                    r0,
                    c0,
                    r1,
                    c1,
                    ti.row_start_sb[trow + 1] - ti.row_start_sb[trow],
                    ti.col_start_sb[tcol + 1] - ti.col_start_sb[tcol],
                )
            })
        })
        .collect();
    debug_assert_eq!(
        tile_grid
            .iter()
            .map(|t| (t.4 * t.5) as usize)
            .sum::<usize>(),
        (n_sb_x * n_sb_y) as usize,
        "the tile grid must partition every superblock exactly once"
    );
    #[cfg_attr(not(feature = "zenpsy"), allow(unused_mut))]
    let mut ssim_scales = (quality.tune != Tune::Psnr).then(|| {
        crate::allintra_vis::ssim_rdmult_scaling_factors(&src_y, stride, mi_cols, mi_rows, bd)
    });
    #[cfg(feature = "zenpsy")]
    if let Some((ov_factors, ov_cols, ov_rows)) =
        psy.as_deref().and_then(|o| o.rdmult_factors_16x16)
    {
        match &mut ssim_scales {
            Some((base, cols, rows))
                if *cols == ov_cols && *rows == ov_rows && base.len() == ov_factors.len() =>
            {
                for (b, &f) in base.iter_mut().zip(ov_factors.iter()) {
                    *b *= f;
                }
            }
            _ => {
                ssim_scales = Some((ov_factors.to_vec(), ov_cols, ov_rows));
            }
        }
    }

    // ---- zenaom: the SCM trial encode ------------------------------------
    // `av1_determine_sc_tools_with_encoding` (encoder_utils.c:1220): two
    // quick fixed-32x32 trial encodes at `q = max(q, 244)` decide whether a
    // detector-NEGATIVE key frame should code screen-content tools after
    // all. In C the call site sits in `encode_with_recode_loop`, which the
    // one-pass + no-lookahead allintra envelope never reaches
    // (`recode_loop == DISALLOW_RECODE` — KB-66), so `LibaomExact` never runs
    // it. `Zenaom` opts in: the detector already exposes its raw counts, so
    // the trial is gated to content where it could plausibly flip — the
    // detector margin (a quarter of the way to the positive threshold) or a
    // caller-supplied `screen_likelihood` hint (e.g. zenanalyze's
    // `patch_fraction`) at [`SCM_TRIAL_HINT_MIN`]. Obvious photos pay
    // nothing.
    //
    // C's own skip guards (encoder_utils.c:1235-1237 + the
    // `!disable_extra_sc_testing` call-site gate): `use_nonrd_pick_mode`
    // (allintra speed >= 8), superres, detector-already-positive, not a key
    // frame (always is, here), forward key frame (none in this envelope),
    // REALTIME mode (this is allintra). `disable_extra_sc_testing` is a
    // GOOD-mode cascade arm the allintra setter never touches.
    let detector_allow_sct = sct.allow_screen_content_tools;
    if cfg.mode == KeyFrameMode::Zenaom
        && !detector_allow_sct
        && !superres
        && !sf_probe.use_nonrd_pick_mode
        // A tools-on trial pass can only differ when a screen tool is
        // actually searchable — with both knobs off the passes are
        // identical and the cost is pure waste.
        && (cfg.enable_palette || cfg.enable_intrabc)
    {
        // The detector's raw `allow_screen_content_tools` score is
        // `(count_palette - count_photo/16) * 2560 > area` — nominate the
        // trial whenever that score is merely positive (see the gate
        // rationale above `SCM_TRIAL_HINT_MIN`), or the caller's hint did.
        let margin_nominated = sct.count_palette * 16 > sct.count_photo;
        let hint_nominated = cfg
            .screen_likelihood
            .is_some_and(|l| l >= SCM_TRIAL_HINT_MIN);
        if margin_nominated || hint_nominated {
            let inp = ScmTrialInputs {
                cfg,
                bd,
                src_y: &src_y,
                src_u: &src_u,
                src_v: &src_v,
                stride,
                enc_w,
                h,
                enc_cw,
                ch,
                mi_rows,
                mi_cols,
                sb_mi,
                sb_block,
                tile_grid: &tile_grid,
                ssim_scales: &ssim_scales,
                enable_filter_intra: seq.seq_header.enable_filter_intra,
                allow_update_cdf: tools.cdf_update_mode != 0,
                separate_uv_delta_q: seq.color_config.separate_uv_delta_q,
                is_screen_content_type: sct.is_screen_content_type,
                detector_allow_sct,
            };
            scm_trial_determine(&inp, &mut sct, crate::rc::base_qindex_from_cq(cfg.cq_level));
        }
    }
    #[cfg(feature = "zenpsy")]
    let base_q_override = psy
        .as_deref()
        .and_then(|o| o.base_qindex)
        .or_else(|| tpl.map(|(_, _, q)| q));
    #[cfg(not(feature = "zenpsy"))]
    let base_q_override = tpl.map(|(_, _, q)| q);
    let mut p = derive_frame_header_with_quantizer(cfg, &seq, &sct, tile_info, base_q_override);
    let qindex = p.quant.base_qindex;
    let coded_lossless = p.coded_lossless;
    // `av1_allow_palette` (blockd.h:1503) is `allow_screen_content_tools &&
    // enable_palette && bsize in [BLOCK_8X8, 64x64]` — the frame-level half is
    // these two, and the per-block half lives in the search. On a
    // detector-negative (photographic) frame this is `false` and every palette
    // path below is inert by construction.
    let search_palette = sct.allow_screen_content_tools && cfg.enable_palette;

    // ---- quantizer + cost tables -----------------------------------------
    // The chroma deltas and QM levels came out of `av1_set_quantizer` in
    // `derive_frame_header`; `--sharpness` is `av1_build_quantizer`'s rounding
    // bias (`sharpness_adjustment`, av1_quantize.c:607).
    let mut quants = Quants::zeroed();
    let mut deq = Dequants::zeroed();
    av1_build_quantizer(
        bd,
        p.quant.y_dc_delta_q,
        p.quant.u_dc_delta_q,
        p.quant.u_ac_delta_q,
        p.quant.v_dc_delta_q,
        p.quant.v_ac_delta_q,
        &mut quants,
        &mut deq,
        quality.sharpness,
    );
    let rows_y = set_q_index(&quants, &deq, qindex as usize, 0);
    let rows_u = set_q_index(&quants, &deq, qindex as usize, 1);
    let rows_v = set_q_index(&quants, &deq, qindex as usize, 2);
    let qm_levels = p.quant.using_qmatrix.then_some([
        p.quant.qmatrix_level_y as usize,
        p.quant.qmatrix_level_u as usize,
        p.quant.qmatrix_level_v as usize,
    ]);

    let enable_filter_intra = seq.seq_header.enable_filter_intra;
    let real = derive_real_costs(
        &KfFrameContext::default_for_qindex(qindex),
        enable_filter_intra,
        None,
    );
    // The rdmult tuning arm: IQ / SSIMULACRA2 share the SSIM weight.
    let rdmult = av1_compute_rd_mult_based_on_qindex(
        bd,
        FrameUpdateType::Kf,
        qindex,
        quality.tune.metric(),
        if allintra {
            EncMode::Allintra
        } else {
            EncMode::Good
        },
    );
    let tune = crate::TuneKnobs {
        use_qm_dist_metric: quality.qm_dist_metric,
        iq_tuning: quality.tune != Tune::Psnr,
    };

    // ---- speed features ---------------------------------------------------
    // `set_allintra`'s `allow_screen_content_tools`-reading arms see the
    // DETECTOR's value even when the zenaom trial flipped `sct`: C's cascade
    // (`av1_check_initial_width` -> the three `av1_set_speed_features_*`
    // passes) runs before the encode loop the trial lives in.
    let mut sf = SpeedFeatures::set_allintra(speed, detector_allow_sct, bd > 8);
    // The modelled arms of `set_allintra_speed_feature_framesize_dependent`
    // (speed_features.c:166) and the ALLINTRA-reachable arms of
    // `av1_set_speed_features_qindex_dependent` (:2872) — C's second and third
    // passes, both framesize-blind in the `set_allintra` setter itself. Both
    // read `cm->width`, which under superres is the CODED width.
    if allintra {
        sf.apply_allintra_framesize_dependent(enc_w, h, speed);
        sf.apply_allintra_qindex_dependent(enc_w, h, qindex, speed);
        // ALLINTRA enables tx-type stats pruning from speed 2 at 480p.
        sf.prune_tx_type_using_stats = if enc_w.min(h) < 480 || speed < 2 {
            0
        } else if speed >= 4 {
            2
        } else {
            1
        };
    } else {
        sf.apply_good_key_frame_overrides(speed, enc_w.min(h), qindex);
    }

    // ---- delta-q (`setup_delta_q`, encodeframe.c:316-375) -----------------
    // The per-superblock qindex is re-derived INSIDE the search/pack walk (the
    // `DeltaQFrameCtx` below carries the inputs); this replay exists to derive
    // the frame-level `delta_q_present` — C clears it post-encode when no SB
    // produced a nonzero delta (encodeframe.c:2450) — and, under
    // `--delta-lf-mode`, the per-SB `delta_lf_from_base` the loop-filter
    // search reads. It walks TILE order with the per-tile base reset
    // (encodeframe.c:1232-1239 / bitstream.c:1745-1751, KB-39), and at the
    // nonrd speeds (>= 8) routes modes 2/3 through `setup_delta_q_nonrd`
    // (encodeframe.c:598), which never consults their maps (KB-46).
    let deltaq_live = quality.deltaq_mode != DeltaQMode::Off && qindex > 0;
    let nonrd_delta_q = sf.use_nonrd_pick_mode;
    let objective_deltaq =
        tpl.and_then(|(params, index, _)| params.objective_delta_q(index, bd, qindex, sb_mi));
    let weber_map = (deltaq_live && quality.deltaq_mode == DeltaQMode::PerceptualAi).then(|| {
        crate::allintra_vis::av1_set_mb_wiener_variance(
            &src_y,
            0,
            stride,
            mi_rows,
            mi_cols,
            qindex,
            bd,
            &quants,
            &deq,
            sb_block,
            sb_mi,
            !tools.enable_intra_edge_filter,
        )
    });
    #[cfg(feature = "zenpsy")]
    let psy_sb_qindex = psy.as_deref().and_then(|o| o.sb_qindex);
    #[cfg(not(feature = "zenpsy"))]
    let psy_sb_qindex: Option<(&[i32], i32)> = None;
    let (sb_qindex, delta_q_present, delta_q_res) = if let Some((grid, res)) = psy_sb_qindex {
        if qindex > 0 {
            let (per_sb, used) =
                replay_sb_qindex_tile_order(&tile_grid, n_sb_x, sb_mi, qindex, |row, col, prev| {
                    let sb_r = row / sb_mi;
                    let sb_c = col / sb_mi;
                    let idx = (sb_r * n_sb_x + sb_c) as usize;
                    let raw = grid.get(idx).copied().unwrap_or(qindex);
                    crate::allintra_vis::av1_adjust_q_from_delta_q_res(res, prev, raw)
                });
            (per_sb, used, res)
        } else {
            (Vec::new(), false, 0)
        }
    } else if let Some(model) = &objective_deltaq {
        let (per_sb, used) =
            replay_sb_qindex_tile_order(&tile_grid, n_sb_x, sb_mi, qindex, |row, col, previous| {
                model.sb_qindex(row, col, previous)
            });
        (per_sb, used, crate::tpl_model::OBJECTIVE_DELTA_Q_RES)
    } else if deltaq_live {
        let res = match quality.deltaq_mode {
            DeltaQMode::VarianceBoost => crate::allintra_vis::variance_boost_delta_q_res(qindex),
            _ => crate::allintra_vis::DELTA_Q_RES_PERCEPTUAL,
        };
        let num_pels_log2 = (sb_px * sb_px).trailing_zeros();
        // `av1_rc_bits_per_mb`'s `is_screen_content_type` (ratectrl.c:276) —
        // the stricter DETECTED type, not `allow_screen_content_tools`
        // (encoder.c:2420-2422 vs :2409).
        let dq2_screen = sct.is_screen_content_type;
        let (per_sb, used) = replay_sb_qindex_tile_order(
            &tile_grid,
            n_sb_x,
            sb_mi,
            qindex,
            |mi_row, mi_col, running| {
                let sb_off = mi_row as usize * 4 * stride + mi_col as usize * 4;
                let adj = match quality.deltaq_mode {
                    // `setup_delta_q_nonrd` (encodeframe.c:246-277) at nonrd
                    // speeds: modes 2/3 get the base qindex; VARIANCE_BOOST
                    // still computes its boost — but the DEFERRED emit keeps
                    // `xd->current_base_qindex` at the frame base for the whole
                    // tile, so the deadzone adjust runs against `qindex`, not
                    // the advancing `running` (KB-58).
                    _ if nonrd_delta_q => {
                        let raw = if quality.deltaq_mode == DeltaQMode::VarianceBoost {
                            crate::allintra_vis::variance_boost_raw_qindex(
                                &src_y,
                                sb_off,
                                stride,
                                bd,
                                qindex,
                                quality.deltaq_strength,
                            )
                        } else {
                            qindex
                        };
                        crate::allintra_vis::av1_adjust_q_from_delta_q_res(res, qindex, raw)
                    }
                    DeltaQMode::VarianceBoost => crate::allintra_vis::setup_delta_q_variance_boost(
                        &src_y,
                        sb_off,
                        stride,
                        bd,
                        qindex,
                        quality.deltaq_strength,
                        res,
                        running,
                    ),
                    DeltaQMode::PerceptualAi => crate::allintra_vis::setup_delta_q_perceptual_ai(
                        weber_map.as_ref().expect("map built for mode 3"),
                        qindex,
                        bd,
                        res,
                        sb_mi,
                        mi_row,
                        mi_col,
                        running,
                    ),
                    DeltaQMode::Perceptual => crate::allintra_vis::setup_delta_q_perceptual(
                        &src_y,
                        sb_off,
                        stride,
                        bd,
                        qindex,
                        dq2_screen,
                        sb_px,
                        sb_px,
                        num_pels_log2,
                        res,
                        running,
                    ),
                    DeltaQMode::Off => unreachable!("deltaq_live"),
                };
                if aom_dsp::trace_on!(aom_dsp::trace::Trace::Dq) {
                    aom_dsp::trace_out!(
                        "[dq-port] sb({},{}) mode={:?} adj={} base={} run={} res={}",
                        mi_row / sb_mi,
                        mi_col / sb_mi,
                        quality.deltaq_mode,
                        adj,
                        qindex,
                        running,
                        res
                    );
                }
                adj
            },
        );
        (per_sb, used, res)
    } else {
        (Vec::new(), false, 0)
    };
    p.delta_q.delta_q_present = delta_q_present;
    p.delta_q.delta_q_res = if delta_q_present { delta_q_res } else { 1 };
    // `--delta-lf-mode=1`: `enable_deltalf_mode = (deltaq_mode != NO_DELTA_Q)
    // && deltalf_mode` (av1_cx_iface.c:1326) -> `delta_lf_present_flag`
    // (encodeframe.c:2321); DEFAULT_DELTA_LF_RES = 2, single (not multi).
    let delta_lf_present = quality.delta_lf && delta_q_present;
    p.delta_q.delta_lf_present = delta_lf_present;
    p.delta_q.delta_lf_res = if delta_lf_present { 2 } else { 1 };
    p.delta_q.delta_lf_multi = false;

    // `av1_set_mb_ssim_rdmult_scaling` (encoder.c:4301-4305): under a
    // perceptual tune (SSIM/IQ/SSIMULACRA2) the per-16x16 rdmult scaling
    // grid is derived from the border-extended source ONCE per frame;
    // `setup_block_rdmult`'s `av1_set_ssim_rdmult` arm then folds a
    // node-local geometric mean into `x->rdmult` at EVERY partition node
    // and leaf (partition_search.c:628-631), making rdmult position+size
    // dependent (KB-59). `pre_rdmult`/`intra_modifier` are per-SB — the
    // pack's per-SB env restamps them. (`ssim_scales` itself is built before
    // the zenaom trial above — it is source-derived and q-invariant, so the
    // trial passes and this env share one copy.)

    let mut env = SbEncodeEnv {
        stop: None,
        ref_frame: None,
        do_border_pad: keep_reference && cfg.usage == 0 && quality.sharpness != 3,
        sb_size: sb_block,
        mi_rows,
        mi_cols,
        // `cm->width` / `cm->height` — the TRUE (coded) crop (KB-28).
        frame_width: enc_w as i32,
        frame_height: h as i32,
        // Placeholders — the real per-tile bounds are stamped in before every
        // `pack_tile` / `pack_tile_from_trees_lr` call below. They MATTER:
        // C's `av1_tile_set_row` / `_col` clamp the ends with
        // `AOMMIN(.., mi_rows/mi_cols)`, and a past-the-end sentinel instead of
        // that clamp changes the search's frame-edge decisions.
        // MEASURED 2026-09-02 by reverting to `1 << 16`: 131x131, 132x64,
        // 132x128, 132x132, 196x64, 196x196, 260x260 and 261x261 (textured
        // 4:2:0 cq32 speed 0) ALL diverge from real aomenc with the sentinel
        // and are ALL byte-identical with the clamp. Four of them had been
        // pinned in the gate as "RD near-ties"; they were this.
        tile_row_start: 0,
        tile_col_start: 0,
        tile_row_end: mi_rows,
        tile_col_end: mi_cols,
        monochrome: cfg.monochrome,
        ss_x: cfg.ss_x,
        ss_y: cfg.ss_y,
        bd,
        lossless: coded_lossless,
        reduced_tx_set_used: p.reduced_tx_set_used,
        disable_edge_filter: !seq.seq_header.enable_intra_edge_filter,
        filter_type: 0,
        stride,
        src_y: &src_y,
        src_u: &src_u,
        src_v: &src_v,
        src_y_frame: &src_y,
        base_y: 0,
        base_uv: 0,
        rows_y: &rows_y,
        rows_u: &rows_u,
        rows_v: &rows_v,
        rdmult,
        ssim: ssim_scales
            .as_ref()
            .map(|(factors, cols, _)| crate::encode_sb::SsimRdmult {
                factors,
                cols: *cols,
                pre_rdmult: rdmult,
                intra_modifier: 128,
            }),
        sharpness: quality.sharpness,
        // `init_rd_sf`: lossless forces NO_TRELLIS_OPT for every knob value.
        enable_optimize_b: if coded_lossless {
            TrellisOptType::NoTrellisOpt
        } else {
            tools.trellis.opt()
        },
        use_chroma_trellis_rd_mult: sf.use_chroma_trellis_rd_mult,
        coeff_costs_y: &real.coeff_costs_y,
        coeff_costs_uv: &real.coeff_costs_uv,
        txfm_partition_costs: [[0i32; 2]; 21],
        tx_type_costs: &real.tx_type_costs_y,
        qm_levels,
        tune,
        deltaq: (delta_q_present || objective_deltaq.is_some()).then_some(
            crate::encode_sb::DeltaQFrameCtx {
                quants: &quants,
                deq: &deq,
                base_qindex: qindex,
                delta_q_res,
                deltaq_strength: quality.deltaq_strength,
                perceptual_ai: weber_map.as_ref(),
                perceptual_wavelet: (quality.deltaq_mode == DeltaQMode::Perceptual)
                    .then_some(sct.is_screen_content_type),
                objective: objective_deltaq.as_ref(),
                objective_sb_rdmult: None,
                sb_mi,
                delta_lf_present,
                nonrd: nonrd_delta_q,
                custom_sb_qindex: psy_sb_qindex.map(|(grid, _)| (grid, n_sb_x)),
            },
        ),
    };
    // `--disable-trellis-quant`: the search runs trellis iff
    // `is_trellis_used(opt, DRY_RUN_NORMAL)`; the CLI tx-type toggles override
    // the sf-derived policy (C reads oxcf directly in `get_tx_mask`).
    let pol = {
        let skip_trellis = !crate::encode_intra::is_trellis_used(tools.trellis.opt(), false);
        let mut pol = sf
            .tx_type_search_policy(skip_trellis, quality.sharpness)
            .with_tune_knobs(tune);
        pol.enable_flip_idtx = tools.enable_flip_idtx;
        pol.use_intra_dct_only = tools.use_intra_dct_only;
        pol.use_default_intra_tx_type |= tools.use_intra_default_tx_only;
        pol.enable_tx_size_search = tools.enable_tx_size_search;
        pol
    };
    // Chroma-loop tool toggles ride on the UvLoopPolicy (the speed>=3 chroma
    // rebuild in partition_pick spreads `..cfg.uv_lp.clone()`, so they survive).
    let uv_lp = UvLoopPolicy {
        enable_diagonal_intra: tools.enable_diagonal_intra,
        enable_directional_intra: tools.enable_directional_intra,
        enable_smooth_intra: tools.enable_smooth_intra,
        enable_paeth_intra: tools.enable_paeth_intra,
        enable_cfl_intra: tools.enable_cfl_intra,
        enable_angle_delta: tools.enable_angle_delta,
        ..UvLoopPolicy::speed0_allintra()
    };

    // ---- IntraBC (screen content) -----------------------------------------
    // `rd_pick_intrabc_mode_sb`'s frame-wide gates (rdopt.c:3432-3434):
    // `!av1_allow_intrabc(cm) || !enable_intrabc || !mv_sf.use_intrabc ||
    // rt_sf.use_nonrd_pick_mode` -> no DV search for any block. The SEARCH-time
    // `allow_intrabc` (`sct.allow_intrabc`) is a separate quantity from the
    // header bit: C decides it BEFORE the frame from the detector
    // (encoder.c:2416) and only flips the HEADER to 0 afterwards if no block
    // used IntraBC (encodeframe.c:2442). KB-41 roots #7/#8/#10 — the search-time
    // value is what every intra candidate pays `intrabc_cost[0]` against and
    // what `update_stats` adapts the CDF with, so it must survive that flip.
    //
    // `encodeframe.c:2194`: `features->allow_intrabc &= oxcf->kf_cfg
    // .enable_intrabc` runs per-frame BEFORE the search, so a knob-off encode
    // neither searches IntraBC nor charges `intrabc_cost[0]` on any intra
    // candidate. Leaving the detector's raw `sct.allow_intrabc` in the
    // search-time slot over-charged every intra leaf by the flag bit in
    // knob-off screen encodes — a per-LEAF additive that biases partition
    // candidates by their leaf count (SPLIT pays 4x, VERT_B 3x, NONE 1x) and
    // flips lossless near-ties (first observed: 512x384 cq0 s0 screen, node
    // mi(8,8) bs6 SPLIT-vs-VERT_B, +51/leaf ≈ 26-unit flip; also the
    // 256x256 cq0/cq32 off-stream diffs).
    let search_allow_intrabc = sct.allow_intrabc && cfg.enable_intrabc;
    let run_intrabc_search = search_allow_intrabc
        && cfg.enable_intrabc
        && sf.mv_sf.use_intrabc
        && !sf.use_nonrd_pick_mode;
    // C runs IntraBC at coded-lossless too: `av1_txfm_search` dispatches the
    // coeff arm to `av1_pick_uniform_tx_size_type_yrd` ->
    // `choose_smallest_tx_size` (flat TX_4X4 + FWHT) instead of the recursive
    // var-tx quadtree (tx_search.c:3824 `tx_mode_search_type == TX_MODE_SELECT
    // && !xd->lossless[..]`, :3907 `xd->lossless`). The port's arm is
    // `var_tx::choose_smallest_tx_size_inter` (KB-65).
    // `av1_init_search_range(AOMMAX(w, h))` (mcomp.c) — the DV search's step
    // parameter.
    let init_search_range = |size: i32| -> usize {
        let size = size.max(16);
        let mut sr = 0usize;
        while (size << sr) < 1023 {
            sr += 1;
        }
        sr.min(9)
    };
    // The hash table is built ONCE from the SOURCE luma: C sets
    // `xd->plane[i].pre[0]` from `xd->cur_buf`, and `xd->cur_buf = cpi->source`
    // (encoder.c:4121), so both the hash candidates and the full-pel search
    // measure against the SOURCE, not the reconstruction (KB-15 root #5 — the
    // port had this wrong once and a source-clone recon initialization masked
    // it everywhere the referenced region was not yet written).
    let ibc_hash = run_intrabc_search.then(|| {
        crate::intrabc_search::build_intrabc_hash_table(&src_y, 0, stride, enc_w, h, bd > 8, 64)
    });
    let kf_init = KfFrameContext::default_for_qindex(qindex);
    let ibc_dv_costs = ibc_hash.as_ref().map(|_| {
        crate::intrabc_search::fill_dv_costs(
            &kf_init.ndvc_joints,
            &kf_init.ndvc_comp0,
            &kf_init.ndvc_comp1,
        )
    });
    let ibc_txfm_costs = crate::intrabc_search::fill_txfm_partition_costs(
        &crate::intrabc_search::DEFAULT_TXFM_PARTITION_CDF,
    );
    let ibc_frame = match (ibc_hash.as_ref(), ibc_dv_costs.as_ref()) {
        (Some(hash), Some(dv_costs)) => Some(crate::partition_pick::IntrabcFrameCfg {
            hash,
            dv_costs,
            txfm_partition_costs: ibc_txfm_costs,
            // KB-15 root-3 class: `error_per_bit` is recomputed per block from
            // `x->rdmult`, not taken from the frame-init value.
            error_per_bit: (rdmult >> 6).max(1),
            mv_step_param: init_search_range(enc_w.max(h) as i32),
            mv_sf: sf.mv_sf,
        }),
        _ => None,
    };
    let pick_cfg = PickFrameCfg {
        fixed_partition_size: None,
        // KB-32: carry the RESOLVED frame-level variance-partition values down
        // rather than letting the walk re-derive them from mi-ALIGNED dims.
        // Inert below speed 7 (the VBP path) and below speed 9 (`is_4k_or_larger`).
        fs_sf: crate::partition_pick::FrameSizeSf {
            vbp: crate::var_part::VbpSf {
                force_large_partition_blocks_intra: sf.force_large_partition_blocks_intra != 0,
                var_part_split_threshold_shift: sf.var_part_split_threshold_shift,
                allintra,
            },
            // `is_4k_or_larger` = `AOMMIN(cm->width, cm->height) >= 2160`.
            is_4k_or_larger: enc_w.min(h) >= 2160,
        },
        inter: None,
        intrabc: ibc_frame,
        search_allow_intrabc,
        intra_tools: crate::partition_pick::IntraToolCfg {
            enable_diagonal_intra: tools.enable_diagonal_intra,
            enable_directional_intra: tools.enable_directional_intra,
            enable_smooth_intra: tools.enable_smooth_intra,
            enable_paeth_intra: tools.enable_paeth_intra,
            enable_angle_delta: tools.enable_angle_delta,
        },
        mode_costs: &real.mode_costs,
        tx_size_costs: &real.tx_size_costs,
        skip_costs: &real.skip_costs,
        tx_type_costs_y: &real.tx_type_costs_y,
        pol: &pol,
        uv_lp: &uv_lp,
        intra_uv_mode_cost: &real.mode_costs.intra_uv_mode_cost,
        cfl_costs: &real.cfl_costs,
        partition_costs: &real.partition_costs,
        partition_cdfs: &real.partition_cdf,
        allintra,
        speed,
        qindex,
        enable_filter_intra,
        enable_tx64: tools.enable_tx64,
        enable_rect_tx: tools.enable_rect_tx,
        intra_pruning_with_hog: sf.intra_pruning_with_hog != 0,
        enable_rect_partitions: tools.enable_rect_partitions,
        // `av1_set_speed_features_qindex_dependent` runs AFTER the allintra
        // setters and overrides at speed 3 ONLY (speed_features.c:3032-3034);
        // its speed <= 2 and speed >= 4 arms equal the allintra values.
        less_rectangular_check_level: if speed == 3 {
            if qindex >= 170 { 1 } else { 2 }
        } else {
            sf.less_rectangular_check_level
        },
        // `set_max_min_partition_size` (partition_strategy.h:214/224):
        // max = min(sf default, CLI dim, sb); min = min(max(sf default, CLI
        // dim), sb).
        max_partition_size: sf
            .default_max_partition_size
            .min(dim_to_bsize(tools.max_partition_size_px))
            .min(sb_block),
        min_partition_size: sf
            .default_min_partition_size
            .max(dim_to_bsize(tools.min_partition_size_px))
            .min(sb_block),
        enable_1to4_partitions: tools.enable_1to4_partitions,
        enable_ab_partitions: tools.enable_ab_partitions,
        allow_screen_content_tools: sct.allow_screen_content_tools,
        qm_levels,
        // `av1_allow_palette`'s frame-level half. `real.palette_costs` is always
        // built; handing it to the search is what turns the RD arm on, and the
        // per-SB refresh in `pack.rs` re-derives it from the ADAPTING search-ctx
        // palette CDFs (KB-41 root #23 — the frame-init table is only SB 0's).
        palette_costs: search_palette.then_some(&real.palette_costs),
    };

    // Optional phase timing (AOM_TIME_PHASES=1): names the serial-vs-parallel
    // split the threading work is measured against. aom_dsp::trace_out! only.
    let phase_timing = aom_dsp::trace_on!(aom_dsp::trace::Trace::TimePhases);
    let phase_t = std::cell::Cell::new(std::time::Instant::now());
    macro_rules! phase_mark {
        ($name:literal) => {
            if phase_timing {
                aom_dsp::trace_out!(
                    "[phase] {:<18} {:>8.1} ms",
                    $name,
                    phase_t.get().elapsed().as_secs_f64() * 1e3
                );
                phase_t.set(std::time::Instant::now());
            }
        };
    }

    // ---- phase 1: search + encode (bits discarded) ------------------------
    // C's `encode_frame_internal`: adapt a tile context, produce the
    // reconstruction, count `txb_split_count`. The bits go to a throwaway
    // coder; only the trees, the recon and the split count are kept.
    // KB-41 root #12: `update_stats`' tx-size gate is the SEARCH-time
    // DEFAULT_EVAL tx mode (rdopt_utils.h:494), not the final header one. The
    // nonrd speeds still search SELECT; `--enable-tx-size-search=0` selects
    // `USE_LARGESTALL` -> TX_MODE_LARGEST on the RD speeds (KB-42).
    let search_tx_mode_is_select =
        !coded_lossless && (tools.enable_tx_size_search || sf.use_nonrd_pick_mode);
    let phase1_pack_cfg = PackCfg {
        enable_filter_intra,
        tx_mode_is_select: search_tx_mode_is_select,
        signal_gate: qindex > 0,
        allow_update_cdf: !p.prefix.disable_cdf_update,
        base_qindex: qindex,
        delta_q_present,
        delta_q_res: if delta_q_present { delta_q_res } else { 0 },
        allow_screen_content_tools: sct.allow_screen_content_tools,
        // DURING `av1_encode_frame` the frame's `allow_intrabc` is still the
        // SEARCH-time decision — the flip to 0 happens at its very end
        // (encodeframe.c:2442), after this walk. So phase 1 writes the
        // `use_intrabc` flag exactly where C's encode pass writes it, and the
        // final pack below uses the flipped bit instead.
        allow_intrabc: search_allow_intrabc,
        search_allow_intrabc,
        search_tx_mode_is_select,
    };

    #[cfg(feature = "zenpsy")]
    let mut resumed_ckpt = psy.as_deref_mut().and_then(|o| o.resume_checkpoint.take());
    #[cfg(feature = "zenpsy")]
    let save_ckpt = psy
        .as_deref()
        .is_some_and(|o| o.save_checkpoint && resumed_ckpt.is_none());
    #[cfg(feature = "zenpsy")]
    let skip_if_unchanged =
        resumed_ckpt.is_some() && psy.as_deref().is_some_and(|o| o.skip_pack_if_unchanged);
    #[cfg(feature = "zenpsy")]
    let mut resumed_cdef: Option<crate::pickcdef::CdefSearchResult> = None;
    #[cfg(feature = "zenpsy")]
    let mut resumed_lr: Option<aom_dsp::restore::pick::LrSearchOutcome> = None;
    #[cfg(feature = "zenpsy")]
    let mut saved_cdef_res: Option<crate::pickcdef::CdefSearchResult> = None;
    #[cfg(feature = "zenpsy")]
    let mut saved_lr_outcome: Option<aom_dsp::restore::pick::LrSearchOutcome> = None;

    // Phase-1 parallel frontier = tile ROWS. Every read the walk makes is
    // tile-bounded (intra-pred availability is `mi_row > tile_row_start`,
    // IntraBC's DV limits clamp to `tile.mi_row_start`, and no post-filter
    // runs inside the tile walk), so disjoint `split_at_mut` bands of the
    // recon planes + banded source slices give each worker a sound `&mut`
    // region — no unsafe. The ONE exception is the CNN-prune window, which
    // reads the crop-clamped frame through `env.src_y_frame` (always the
    // full plane). `SbEncodeEnv::base_y`/`base_uv` carry each band's origin
    // so the walk's absolute-mi offset math is unchanged (`abs - base`).
    let n_workers = (if cfg.threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        cfg.threads
    })
    .max(1)
    .min(n_tile_rows.max(1));
    let total_sbs = (n_sb_x * n_sb_y) as u64;
    let mut stages_state = pulse.map(|p| {
        let (st, [k0, k1, k2, k3, k4]) = how_far::Stages::define(
            p,
            [
                how_far::PhaseSpec::new("tile_search", 70, how_far::Total::Exact(total_sbs))
                    .units("superblocks"),
                how_far::PhaseSpec::new("loop_filter", 10, how_far::Total::Unknown).units("rows"),
                how_far::PhaseSpec::new("cdef", 5, how_far::Total::Unknown).units("rows"),
                how_far::PhaseSpec::new("restoration", 10, how_far::Total::Unknown).units("rows"),
                how_far::PhaseSpec::new("pack", 5, how_far::Total::Exact(total_sbs))
                    .units("superblocks"),
            ],
        );
        (st, [Some(k0), Some(k1), Some(k2), Some(k3), Some(k4)])
    });
    let frame_result = (|| -> Result<EncodedKeyFrame, KeyFrameError> {
        let mut trees: Vec<SbTree> = Vec::new();
        let mut recon_y: Vec<u16> = Vec::new();
        let mut recon_u: Vec<u16> = Vec::new();
        let mut recon_v: Vec<u16> = Vec::new();
        let mut deblocked_y: Vec<u16> = Vec::new();
        let mut deblocked_u: Vec<u16> = Vec::new();
        let mut deblocked_v: Vec<u16> = Vec::new();
        let mut mi_grid: Vec<aom_dsp::loopfilter::frame::LfMi> = Vec::new();

        #[cfg_attr(not(feature = "zenpsy"), allow(unused_mut))]
        let mut resumed_from_ckpt = false;
        #[cfg(feature = "zenpsy")]
        if let Some(ckpt) = resumed_ckpt.take() {
            if ckpt.qindex != qindex || ckpt.rdmult != rdmult {
                return Err(KeyFrameError::InternalInvariant(
                    "post-filter checkpoint qindex/rdmult mismatch",
                ));
            }
            let tile_stage = stages_state.as_mut().map(|(st, keys)| {
                st.begin(keys[0].take().expect("tile_search phase started once"))
            });
            if let Some(s) = tile_stage.as_ref().map(|s| s as &dyn how_far::Pulse) {
                s.check().map_err(KeyFrameError::Cancelled)?;
            }
            finish_opt_stage::<(), KeyFrameError>(Ok(()), tile_stage)?;
            let lf_stage = stages_state.as_mut().map(|(st, keys)| {
                st.begin(keys[1].take().expect("loop_filter phase started once"))
            });
            if let Some(s) = lf_stage.as_ref().map(|s| s as &dyn how_far::Pulse) {
                s.check().map_err(KeyFrameError::Cancelled)?;
            }
            finish_opt_stage::<(), KeyFrameError>(Ok(()), lf_stage)?;
            p = ckpt.p_pre_cdef;
            trees = ckpt.trees;
            recon_y = ckpt.recon_y;
            recon_u = ckpt.recon_u;
            recon_v = ckpt.recon_v;
            deblocked_y = ckpt.deblocked_y;
            deblocked_u = ckpt.deblocked_u;
            deblocked_v = ckpt.deblocked_v;
            mi_grid = ckpt.mi_grid;
            resumed_cdef = ckpt.cdef_res;
            resumed_lr = ckpt.lr_outcome;
            resumed_from_ckpt = true;
        }

        if !resumed_from_ckpt {
            recon_y = src_y.clone();
            recon_u = src_u.clone();
            recon_v = src_v.clone();
            // Frame-raster tree slots, filled tile by tile. C's `write_modes` resets the
            // tile context per tile (`av1_reset_loop_restoration` + a fresh copy of
            // `cm->fc`), which is why each tile gets its own `KfFrameContext`.
            let mut frame_trees: Vec<Option<SbTree>> =
                (0..(n_sb_x * n_sb_y)).map(|_| None).collect();
            let tile_stage = stages_state.as_mut().map(|(st, keys)| {
                st.begin(keys[0].take().expect("tile_search phase started once"))
            });
            let tile_res = (|| -> Result<(), KeyFrameError> {
                let stop: Option<&dyn how_far::Pulse> =
                    tile_stage.as_ref().map(|s| s as &dyn how_far::Pulse);
                if n_workers <= 1 {
                    for &(r0, c0, r1, c1, n_tr, n_tc) in &tile_grid {
                        env.tile_row_start = r0;
                        env.tile_col_start = c0;
                        env.tile_row_end = r1;
                        env.tile_col_end = c1;
                        let mut kf_tile = KfFrameContext::default_for_qindex(qindex);
                        let mut scratch = OdEcEnc::new();
                        let t = crate::pack::pack_tile_pulse(
                            &mut scratch,
                            &env,
                            &pick_cfg,
                            &phase1_pack_cfg,
                            &mut kf_tile,
                            &mut recon_y,
                            &mut recon_u,
                            &mut recon_v,
                            r0,
                            c0,
                            n_tr,
                            n_tc,
                            sb_mi,
                            sb_block,
                            stop,
                        )
                        .map_err(KeyFrameError::Cancelled)?;
                        let _ = scratch.done();
                        let (sb_r0, sb_c0) = (r0 / sb_mi, c0 / sb_mi);
                        for (i, tree) in t.into_iter().enumerate() {
                            let sb_r = sb_r0 + i as i32 / n_tc;
                            let sb_c = sb_c0 + i as i32 % n_tc;
                            frame_trees[(sb_r * n_sb_x + sb_c) as usize] = Some(tree);
                        }
                    }
                } else {
                    let n_tr = n_tile_rows;
                    let n_tc = n_tile_cols;
                    // Band bounds per tile-row, in PLANE elements. Tile rows partition
                    // the mi grid, and their starts are SB-aligned, so `r*4 >> ss_y`
                    // chroma rows also partition exactly. The LAST band runs to the end
                    // of the plane: `buf_h`/`stride` carry border-extension padding past
                    // `mi_rows*4`, and the bottom (possibly partial) SB row's HOG window
                    // and recon writes legitimately reach into it. Interior bands end
                    // exactly at their tile-row bound — recon writes never cross a tile
                    // row, so disjoint `&mut` bands suffice.
                    let band_y: Vec<(usize, usize)> = (0..n_tr)
                        .map(|tr| {
                            let t = &tile_grid[tr * n_tc];
                            let end = if tr == n_tr - 1 {
                                recon_y.len()
                            } else {
                                t.2 as usize * 4 * stride
                            };
                            (t.0 as usize * 4 * stride, end)
                        })
                        .collect();
                    let band_uv: Vec<(usize, usize)> = (0..n_tr)
                        .map(|tr| {
                            let t = &tile_grid[tr * n_tc];
                            let end = if tr == n_tr - 1 {
                                recon_u.len()
                            } else {
                                ((t.2 as usize * 4) >> cfg.ss_y) * stride
                            };
                            (((t.0 as usize * 4) >> cfg.ss_y) * stride, end)
                        })
                        .collect();
                    let y_bands = split_row_bands(&mut recon_y, &band_y);
                    let u_bands = split_row_bands(&mut recon_u, &band_uv);
                    let v_bands = split_row_bands(&mut recon_v, &band_uv);
                    let workers = n_workers.min(n_tr);
                    let env = &env;
                    let pick_cfg = &pick_cfg;
                    let phase1_pack_cfg = &phase1_pack_cfg;
                    // Move closures capture by value — rebind every shared input as a
                    // `Copy` slice/ref so all workers see the same data.
                    let tile_grid = tile_grid.as_slice();
                    let band_y = band_y.as_slice();
                    let band_uv = band_uv.as_slice();
                    let src_y = src_y.as_slice();
                    let src_u = src_u.as_slice();
                    let src_v = src_v.as_slice();
                    // Bands are handed out through a shared cursor instead of a static
                    // assignment: a worker that finishes a cheap row early pulls the next
                    // untaken row rather than idling behind whoever drew the heavy chunk.
                    // Each `&mut` band comes out of its `Vec::into_iter` exactly once, so
                    // ownership stays disjoint; the merge below keys on the tile index,
                    // so the schedule can vary run to run while the OUTPUT stays
                    // deterministic. All three iterators hold exactly `n_tr` bands and
                    // advance under the same lock, so they exhaust together — `None`
                    // means the grid is fully claimed, not an error path.
                    let bands = std::sync::Mutex::new((
                        y_bands.into_iter().enumerate(),
                        u_bands.into_iter(),
                        v_bands.into_iter(),
                    ));
                    // `par::map_workers` = std::thread::scope by default, or the host's
                    // rayon pool under the `rayon` feature — same tasks either way.
                    let worker_results = aom_dsp::par::map_workers(workers, move |_w| {
                        let mut out: Vec<(usize, Vec<SbTree>)> = Vec::new();
                        loop {
                            let Some((tr, wy, wu, wv)) = ({
                                let mut g = bands.lock().unwrap_or_else(|p| p.into_inner());
                                let (y, u, v) = &mut *g;
                                match (y.next(), u.next(), v.next()) {
                                    (Some((tr, wy)), Some(wu), Some(wv)) => Some((tr, wy, wu, wv)),
                                    _ => None,
                                }
                            }) else {
                                break;
                            };
                            for tc in 0..n_tc {
                                let &(r0, c0, r1, c1, n_tr_s, n_tc_s) = &tile_grid[tr * n_tc + tc];
                                let env_w = crate::encode_sb::SbEncodeEnv {
                                    stop: None,
                                    tile_row_start: r0,
                                    tile_col_start: c0,
                                    tile_row_end: r1,
                                    tile_col_end: c1,
                                    base_y: band_y[tr].0,
                                    base_uv: band_uv[tr].0,
                                    // Source reads are immutable — the slice may
                                    // safely run past the band end (reads below a
                                    // tile row, e.g. the bottom SB's padded
                                    // region, stay correct). Reads ABOVE the band
                                    // start are still impossible; the one such
                                    // reader uses `src_y_frame` instead.
                                    src_y: &src_y[band_y[tr].0..],
                                    src_u: &src_u[band_uv[tr].0..],
                                    src_v: &src_v[band_uv[tr].0..],
                                    ..*env
                                };
                                let mut kf_tile = KfFrameContext::default_for_qindex(qindex);
                                let mut scratch = OdEcEnc::new();
                                let t = crate::pack::pack_tile_pulse(
                                    &mut scratch,
                                    &env_w,
                                    pick_cfg,
                                    phase1_pack_cfg,
                                    &mut kf_tile,
                                    &mut wy[..],
                                    &mut wu[..],
                                    &mut wv[..],
                                    r0,
                                    c0,
                                    n_tr_s,
                                    n_tc_s,
                                    sb_mi,
                                    sb_block,
                                    stop,
                                )?;
                                let _ = scratch.done();
                                out.push((tr * n_tc + tc, t));
                            }
                        }
                        Ok::<_, enough::StopReason>(out)
                    });
                    for tile_results in worker_results {
                        for (tile_idx, t) in tile_results.map_err(KeyFrameError::Cancelled)? {
                            let (r0, c0, _, _, _, n_tc_s) = tile_grid[tile_idx];
                            let (sb_r0, sb_c0) = (r0 / sb_mi, c0 / sb_mi);
                            for (i, tree) in t.into_iter().enumerate() {
                                let sb_r = sb_r0 + i as i32 / n_tc_s;
                                let sb_c = sb_c0 + i as i32 % n_tc_s;
                                frame_trees[(sb_r * n_sb_x + sb_c) as usize] = Some(tree);
                            }
                        }
                    }
                }
                Ok(())
            })();
            finish_opt_stage(tile_res, tile_stage)?;
            trees = frame_trees
                .into_iter()
                .map(|t| {
                    t.ok_or(KeyFrameError::InternalInvariant(
                        "a superblock was not covered by any tile",
                    ))
                })
                .collect::<Result<_, _>>()?;

            // `av1_encode_frame` (encodeframe.c:2796-2799): the frame codes
            // TX_MODE_LARGEST when the search ran at TX_MODE_SELECT and NO block split
            // its transform. Counted off this port's own winner trees.
            let splits = txb_split_count(&trees, mi_rows, mi_cols, n_sb_x, sb_mi, sb_block);
            p.tx_mode_select = search_tx_mode_is_select && splits > 0;

            // `av1_encode_frame`'s closing flip (encodeframe.c:2442): the header codes
            // `allow_intrabc = 1` only if a block ACTUALLY used IntraBC. Exactly the
            // same shape as `tx_mode_select` above — a header field the search decides
            // and the pack then writes — which is why both are set here off this port's
            // own winner trees rather than guessed before the walk.
            p.allow_intrabc = search_allow_intrabc && trees.iter().any(SbTree::any_intrabc);
            // The delta-q header omits the delta-loop-filter flag on IntraBC frames.
            p.delta_q.allow_intrabc = p.allow_intrabc;
            // `uncompressed_header` SKIPS loop_filter_params, cdef_params and
            // lr_params entirely when `allow_intrabc` is set (`write_uncompressed_header`
            // gates all three; the DECODER skips them the same way). The three sub-header
            // structs carry their own copy of the bit, so failing to propagate it here
            // does not merely mis-size the header — it emits three syntax elements the
            // decoder never reads, desynchronising the tile group that follows in the
            // same OBU_FRAME. Caught by `screen_content_tools_byte_match_real_aomenc`
            // as a constant +3 bytes with a byte-IDENTICAL tile payload, which is the
            // signature of a header-length bug rather than an RD divergence.
            p.loopfilter.allow_intrabc = p.allow_intrabc;
            p.cdef.allow_intrabc = p.allow_intrabc;
            p.restoration.allow_intrabc = p.allow_intrabc;

            phase_mark!("lf_pick");
            let lf_stage = stages_state.as_mut().map(|(st, keys)| {
                st.begin(keys[1].take().expect("loop_filter phase started once"))
            });
            let postfilter =
                !p.allow_intrabc && (cfg.enable_cdef || seq.seq_header.enable_restoration);
            let lf_res = (|| -> Result<(), KeyFrameError> {
                let stop: Option<&dyn how_far::Pulse> =
                    lf_stage.as_ref().map(|s| s as &dyn how_far::Pulse);
                if let Some(s) = stop {
                    s.check().map_err(KeyFrameError::Cancelled)?;
                }
                // ---- loop-filter level: derived from THIS port's reconstruction -------
                mi_grid = crate::lf_search::build_lf_mi_grid_mt(
                    &trees, mi_rows, mi_cols, n_sb_x, sb_mi, sb_block, n_workers,
                );
                // `--delta-lf-mode=1`: the LF trial deblock reads per-SB `delta_lf_from_base`
                // through `get_filter_level`; it is `((delta_qindex / 4 + res / 2) & ~(res - 1))`
                // clamped, `res = DEFAULT_DELTA_LF_RES = 2` (encodeframe.c:380), off the SAME
                // per-SB qindex the pack coded (tile order, KB-39).
                if delta_lf_present {
                    let dlf_per_sb: Vec<i32> = sb_qindex
                        .iter()
                        .map(|&adj| ((((adj - qindex) / 4) + 1) & !1).clamp(-63, 63))
                        .collect();
                    crate::lf_search::stamp_lf_delta_lf(
                        &mut mi_grid,
                        &dlf_per_sb,
                        mi_rows,
                        mi_cols,
                        n_sb_x,
                        sb_mi,
                    );
                }
                let lf_frame = LfSearchFrame {
                    recon_y: &recon_y,
                    recon_u: &recon_u,
                    recon_v: &recon_v,
                    src_y: &src_y,
                    src_u: &src_u,
                    src_v: &src_v,
                    stride,
                    crop_width: enc_w as u32,
                    crop_height: h as u32,
                    ss_x: cfg.ss_x,
                    ss_y: cfg.ss_y,
                    bd: i32::from(bd),
                    monochrome: cfg.monochrome,
                    mi: &mi_grid,
                    mi_rows,
                    mi_cols,
                    delta_lf_present,
                };
                // `frame_lf_sharpness` (picklpf.c:220-247): `--sharpness` under ALLINTRA,
                // with the optional qindex-adaptive cap `--enable-adaptive-sharpness`.
                let lf_sharpness = crate::lf_search::frame_lf_sharpness(
                    allintra,
                    quality.tune != Tune::Psnr,
                    quality.sharpness,
                    quality.adaptive_sharpness,
                    qindex,
                );
                // `lpf_sf.lpf_pick`: LPF_PICK_FROM_FULL_IMAGE (DUAL) at allintra speed
                // 0..=3, ..._NON_DUAL at 4/5 (speed_features.c:496), and the CLOSED-FORM
                // LPF_PICK_FROM_Q at speed >= 6 (:559) — no search at all, the level is a
                // fit on the AC quantizer. `loopfilter_frame` (encoder.c:2875-2886) runs
                // `av1_pick_filter_level` only when `is_loopfilter_used(cm)` =
                // `!coded_lossless && !large_scale`, so a coded-lossless frame keeps
                // `cm->lf`'s zeroed levels (byte-inert — the header writer skips the whole
                // loop-filter block — but running a search C never runs would be a lie
                // about what this models).
                // bd8 only: the staged u8 planes, kept past the pick so the deblock
                // APPLY can filter the u8 recon natively and widen once into
                // `deblocked` (the u16 clone + narrow + widen round trip collapses to
                // one widen).
                let mut recon8: Option<crate::lf_search::LfSearchFrameU8Bufs> = None;
                let derived_lf = if coded_lossless {
                    LoopFilterLevels {
                        filter_level: [0, 0],
                        filter_level_u: 0,
                        filter_level_v: 0,
                        sharpness: 0,
                    }
                } else if speed >= 6 {
                    pick_filter_level_from_q(qindex, bd, true, lf_sharpness)
                } else if bd == 8 {
                    // bd8 lowbd staging: narrow the six planes u8 ONCE so each trial
                    // copies/filters u8 natively — the u16 path's per-trial u16 copy +
                    // narrow + u8 filter + widen + scalar u16 SSE collapses to a u8
                    // copy + the SAME u8 filter walk + SIMD u8 SSE (picked levels are
                    // bit-identical: every trial SSE is the same integer either way).
                    let lf_bufs = lf_frame.stage_lowbd();
                    let lf_frame8 = lf_frame.as_lowbd(&lf_bufs);
                    let levels = pick_filter_level_mt_pulse(
                        &lf_frame8,
                        allintra,
                        lf_sharpness,
                        speed >= 4,
                        n_workers,
                        stop,
                    )
                    .map_err(KeyFrameError::Cancelled)?;
                    recon8 = Some(lf_bufs);
                    levels
                } else {
                    pick_filter_level_mt_pulse(
                        &lf_frame,
                        allintra,
                        lf_sharpness,
                        speed >= 4,
                        n_workers,
                        stop,
                    )
                    .map_err(KeyFrameError::Cancelled)?
                };
                // `loopfilter_frame` is wrapped whole in `if (!cm->features.allow_intrabc)`
                // (encoder.c:3780), so an IntraBC frame never runs `av1_pick_filter_level`
                // and keeps `cm->lf`'s zeroed levels — the DECODER applies the same rule, so
                // deriving a level here would be a divergence, not a refinement. KB-41
                // root #14 is the other half of the same gate (the LR stage below).
                if p.allow_intrabc {
                    p.loopfilter.filter_level = [0, 0];
                    p.loopfilter.filter_level_u = 0;
                    p.loopfilter.filter_level_v = 0;
                } else {
                    p.loopfilter.filter_level = derived_lf.filter_level;
                    p.loopfilter.filter_level_u = derived_lf.filter_level_u;
                    p.loopfilter.filter_level_v = derived_lf.filter_level_v;
                }
                p.loopfilter.sharpness_level = derived_lf.sharpness;
                if aom_dsp::trace_on!(aom_dsp::trace::Trace::Sct) {
                    aom_dsp::trace_out!(
                        "[lf-port] derived={:?} lf_sharpness={} qindex={} quality.sharpness={}",
                        derived_lf,
                        lf_sharpness,
                        qindex,
                        quality.sharpness
                    );
                }

                phase_mark!("deblock");
                if let Some(s) = stop {
                    s.check().map_err(KeyFrameError::Cancelled)?;
                }
                // ---- post-filter stages: deblock -> CDEF -> loop restoration ----------
                // C's order (`encoder.c` `loopfilter_frame` -> `cdef_restoration_frame`):
                // apply the picked deblock levels, then `av1_cdef_search` + `av1_cdef_frame`
                // on the deblocked recon, then `av1_pick_filter_restoration` on the
                // POST-CDEF recon. `allow_intrabc` disables the whole block
                // (`encoder.c:3780` wraps all of `loopfilter_frame`; KB-41 root #14 —
                // without that gate the LR repack writes units the header never announces
                // and both decoders reject the stream).
                // The deblocked reconstruction, kept separate from the phase-1 recon so the
                // LR search can see BOTH `deblocked` and the post-CDEF `cur` (C saves
                // boundary lines from each: `av1_loop_restoration_save_boundary_lines`
                // calls 0 and 1).
                if postfilter || (keep_reference && !p.allow_intrabc && !coded_lossless) {
                    // `loop_filter_frame` no-ops per plane on a zero level, exactly like
                    // C's apply site (`encoder.c:2887`).
                    let lf_runs =
                        derived_lf.filter_level[0] != 0 || derived_lf.filter_level[1] != 0;
                    if bd == 8 && lf_runs {
                        let params = LfParams {
                            filter_level: derived_lf.filter_level,
                            filter_level_u: derived_lf.filter_level_u,
                            filter_level_v: derived_lf.filter_level_v,
                            sharpness: derived_lf.sharpness,
                            mode_ref_delta_enabled: true,
                            ref_deltas: KF_REF_DELTAS,
                            mode_deltas: KF_MODE_DELTAS,
                            delta_lf_present,
                            delta_lf_multi: false,
                            lossless: [false; 8],
                            seg: Default::default(),
                        };
                        let grid = LfMiGrid {
                            mi: &mi_grid,
                            stride: mi_cols as usize,
                            mi_rows,
                            mi_cols,
                        };
                        // bd8: filter the staged-u8 recon natively (the lf pick's
                        // `stage_lowbd` output, or a fresh narrow when the pick was
                        // skipped), then widen ONCE into the u16 `deblocked` planes the
                        // CDEF/LR searches read — identical pixels to the u16 path's
                        // clone + narrow + u8 filter + widen.
                        let (mut y8, mut u8p, mut v8) = match recon8.take() {
                            Some(b) => (b.recon_y, b.recon_u, b.recon_v),
                            None => (
                                aom_dsp::lowbd::narrow_u16_to_u8(&recon_y),
                                aom_dsp::lowbd::narrow_u16_to_u8(&recon_u),
                                aom_dsp::lowbd::narrow_u16_to_u8(&recon_v),
                            ),
                        };
                        let mut buf8 = aom_dsp::loopfilter::frame::LfFrameBufU8 {
                            y: &mut y8,
                            y_stride: stride,
                            u: &mut u8p,
                            v: &mut v8,
                            uv_stride: stride,
                            crop_width: enc_w as u32,
                            crop_height: h as u32,
                            ss_x: cfg.ss_x,
                            ss_y: cfg.ss_y,
                        };
                        loop_filter_frame_u8_opt_pulse(
                            &mut buf8,
                            &grid,
                            &params,
                            0,
                            cfg.num_planes(),
                            stop,
                        )
                        .map_err(KeyFrameError::Cancelled)?;
                        deblocked_y = vec![0u16; y8.len()];
                        deblocked_u = vec![0u16; u8p.len()];
                        deblocked_v = vec![0u16; v8.len()];
                        aom_dsp::lowbd::widen_u8_to_u16(&y8, &mut deblocked_y);
                        aom_dsp::lowbd::widen_u8_to_u16(&u8p, &mut deblocked_u);
                        aom_dsp::lowbd::widen_u8_to_u16(&v8, &mut deblocked_v);
                    } else {
                        deblocked_y = recon_y.clone();
                        deblocked_u = recon_u.clone();
                        deblocked_v = recon_v.clone();
                        if lf_runs {
                            let params = LfParams {
                                filter_level: derived_lf.filter_level,
                                filter_level_u: derived_lf.filter_level_u,
                                filter_level_v: derived_lf.filter_level_v,
                                sharpness: derived_lf.sharpness,
                                mode_ref_delta_enabled: true,
                                ref_deltas: KF_REF_DELTAS,
                                mode_deltas: KF_MODE_DELTAS,
                                delta_lf_present,
                                delta_lf_multi: false,
                                lossless: [false; 8],
                                seg: Default::default(),
                            };
                            let grid = LfMiGrid {
                                mi: &mi_grid,
                                stride: mi_cols as usize,
                                mi_rows,
                                mi_cols,
                            };
                            let mut buf = LfFrameBuf {
                                y: &mut deblocked_y,
                                y_stride: stride,
                                u: &mut deblocked_u,
                                v: &mut deblocked_v,
                                uv_stride: stride,
                                crop_width: enc_w as u32,
                                crop_height: h as u32,
                                ss_x: cfg.ss_x,
                                ss_y: cfg.ss_y,
                                bd: i32::from(bd),
                            };
                            loop_filter_frame_opt_pulse(
                                &mut buf,
                                &grid,
                                &params,
                                0,
                                cfg.num_planes(),
                                stop,
                            )
                            .map_err(KeyFrameError::Cancelled)?;
                        }
                    }
                }
                Ok(())
            })();
            finish_opt_stage(lf_res, lf_stage)?;
        }
        let postfilter = !p.allow_intrabc && (cfg.enable_cdef || seq.seq_header.enable_restoration);
        #[cfg(feature = "zenpsy")]
        let p_pre_cdef_snap = save_ckpt.then(|| p.clone());

        phase_mark!("cdef");
        let cdef_stage = stages_state
            .as_mut()
            .map(|(st, keys)| st.begin(keys[2].take().expect("cdef phase started once")));
        let mut post_cdef = None;
        let cdef_res = (|| -> Result<Option<CdefPackState>, KeyFrameError> {
            let stop: Option<&dyn how_far::Pulse> =
                cdef_stage.as_ref().map(|s| s as &dyn how_far::Pulse);
            if let Some(s) = stop {
                s.check().map_err(KeyFrameError::Cancelled)?;
            }
            // ---- CDEF: search on the deblocked recon, then APPLY it ---------------
            let cdef_pack = if postfilter && cfg.enable_cdef {
                // `CDEF_ADAPTIVE` (`--enable-cdef=3`, the tune bundle): `apply_adaptive_cdef`
                // needs AOM_Q (always here). C compares `rc_cfg.cq_level`, which
                // `set_encoder_config` fills with `av1_quantizer_to_qindex(cq_level)`
                // (av1_cx_iface.c:1256) — a QINDEX, not the 0..=63 dial — so both the
                // <= 32 off arm and the <= 220 halve arm gate on the mapped value
                // (KB-57). `zero_low_cdef_strengths` is the qindex-dependent
                // ALLINTRA/IQ/SSIMULACRA2 arm at `base_qindex <= 140`
                // (speed_features.c:2886-2891).
                let adaptive = quality
                    .cdef_adaptive
                    .then_some(crate::pickcdef::CdefAdaptive {
                        cq_level: crate::rc::quantizer_to_qindex(cfg.cq_level),
                        zero_low_strengths: (allintra || quality.tune != Tune::Psnr)
                            && qindex <= 140,
                    });
                #[cfg_attr(not(feature = "zenpsy"), allow(unused_mut))]
                let mut cdef_res = {
                    #[cfg(feature = "zenpsy")]
                    let saved = resumed_cdef.take();
                    #[cfg(not(feature = "zenpsy"))]
                    let saved: Option<crate::pickcdef::CdefSearchResult> = None;
                    if let Some(saved) = saved {
                        saved
                    } else {
                        crate::pickcdef::av1_cdef_search_with_decode_adaptation_stop(
                            &CdefSearchFrame {
                                recon_y: &deblocked_y,
                                recon_u: &deblocked_u,
                                recon_v: &deblocked_v,
                                src_y: &src_y,
                                src_u: &src_u,
                                src_v: &src_v,
                                stride,
                                mi: &mi_grid,
                                mi_rows,
                                mi_cols,
                                ss_x: cfg.ss_x,
                                ss_y: cfg.ss_y,
                                monochrome: cfg.monochrome,
                                bd,
                                base_qindex: qindex,
                                rdmult,
                            },
                            sf.cdef_pick_method,
                            adaptive,
                            low_complexity_decode
                                .filter(|sf| sf.adaptive_cdef_mode > 0)
                                .map(|_| 1),
                            stop,
                        )
                        .map_err(KeyFrameError::Cancelled)?
                    }
                };
                #[cfg(feature = "zenpsy")]
                if save_ckpt {
                    saved_cdef_res = Some(cdef_res.clone());
                }
                #[cfg(feature = "zenpsy")]
                if let Some(psy_ov) = psy.as_deref_mut()
                    && let Some(refiner) = psy_ov.filter_refiner.as_deref_mut()
                {
                    let skip: Vec<bool> = mi_grid.iter().map(|m| m.skip_txfm).collect();
                    let changed = refiner.refine_cdef(
                        &[src_y.as_slice(), src_u.as_slice(), src_v.as_slice()],
                        &[
                            deblocked_y.as_slice(),
                            deblocked_u.as_slice(),
                            deblocked_v.as_slice(),
                        ],
                        &skip,
                        stride,
                        mi_rows,
                        mi_cols,
                        &mut cdef_res,
                        qindex,
                        rdmult,
                    )?;
                    psy_ov.cdef_blocks_changed = changed;
                }
                p.cdef.cdef_damping = cdef_res.cdef_damping;
                p.cdef.cdef_bits = cdef_res.cdef_bits;
                p.cdef.nb_cdef_strengths = cdef_res.nb_cdef_strengths;
                p.cdef.cdef_strengths = cdef_res.cdef_strengths;
                p.cdef.cdef_uv_strengths = cdef_res.cdef_uv_strengths;
                // CDEF output feeds restoration search and the video reference.
                let do_cdef = cdef_res.cdef_bits != 0
                    || cdef_res.cdef_strengths[0] != 0
                    || cdef_res.cdef_uv_strengths[0] != 0;
                #[cfg(feature = "zenpsy")]
                let need_post_cdef = seq.seq_header.enable_restoration
                    || (keep_reference
                        && do_cdef
                        && (!skip_if_unchanged
                            || psy.as_deref().is_some_and(|o| o.cdef_blocks_changed > 0)));
                #[cfg(not(feature = "zenpsy"))]
                let need_post_cdef =
                    seq.seq_header.enable_restoration || (keep_reference && do_cdef);
                if need_post_cdef {
                    let [mut cur_y, mut cur_u, mut cur_v] = [
                        deblocked_y.clone(),
                        deblocked_u.clone(),
                        deblocked_v.clone(),
                    ];
                    let skip: Vec<bool> = mi_grid.iter().map(|m| m.skip_txfm).collect();
                    cdef_frame_pulse(
                        &mut cur_y,
                        stride,
                        &mut cur_u,
                        &mut cur_v,
                        stride,
                        &CdefFrameParams {
                            mi_rows,
                            mi_cols,
                            num_planes: cfg.num_planes(),
                            ss_x: cfg.ss_x,
                            ss_y: cfg.ss_y,
                            bit_depth: i32::from(bd),
                            damping: cdef_res.cdef_damping,
                            cdef_strengths: cdef_res.cdef_strengths,
                            cdef_uv_strengths: cdef_res.cdef_uv_strengths,
                            skip_txfm: &skip,
                            unit_strength: &cdef_res.unit_strength,
                        },
                        stop,
                    )
                    .map_err(KeyFrameError::Cancelled)?;
                    post_cdef = Some([cur_y, cur_u, cur_v]);
                }
                Some(CdefPackState {
                    cdef_bits: cdef_res.cdef_bits as u32,
                    unit_strength: cdef_res.unit_strength.clone(),
                    nhfb: cdef_res.nhfb,
                })
            } else {
                None
            };
            Ok(cdef_pack)
        })();
        let cdef_pack = finish_opt_stage(cdef_res, cdef_stage)?;

        phase_mark!("lr_search");
        let lr_stage_handle = stages_state
            .as_mut()
            .map(|(st, keys)| st.begin(keys[3].take().expect("restoration phase started once")));
        let lr_res = (|| -> Result<_, KeyFrameError> {
            let stop: Option<&dyn how_far::Pulse> =
                lr_stage_handle.as_ref().map(|s| s as &dyn how_far::Pulse);
            if let Some(s) = stop {
                s.check().map_err(KeyFrameError::Cancelled)?;
            }
            // ---- loop restoration: `av1_pick_filter_restoration` ------------------
            // `is_restoration_used` (`encoder.h:4431`) = `enable_restoration &&
            // !all_lossless && !large_scale`, plus the `allow_intrabc` gate folded into
            // `postfilter` above.
            // `is_restoration_used` reads the SEQUENCE bit, which speed >= 5 clears
            // (see `derive_sequence_header`) — not the raw `--enable-restoration` knob.
            let lr_stage = postfilter && seq.seq_header.enable_restoration && !coded_lossless;
            let lr_outcome = if lr_stage {
                // With CDEF off the post-CDEF frame IS the deblocked frame.
                let [lr_cur_y, lr_cur_u, lr_cur_v] = post_cdef
                    .as_ref()
                    .map_or([&deblocked_y, &deblocked_u, &deblocked_v], |p| p.each_ref());
                // Costs come from the FRAME-INIT LR CDFs (nothing adapts them before
                // the search in C); rdmult is the frame rdmult.
                let fc0 = KfFrameContext::default_for_qindex(qindex);
                let mut wiener_cost = [0i32; 2];
                let mut sgrproj_cost = [0i32; 2];
                let mut switchable_cost = [0i32; 3];
                cost_tokens_from_cdf(&mut wiener_cost, &fc0.wiener_restore, None);
                cost_tokens_from_cdf(&mut sgrproj_cost, &fc0.sgrproj_restore, None);
                cost_tokens_from_cdf(&mut switchable_cost, &fc0.switchable_restore, None);
                let planes = if cfg.monochrome {
                    vec![LrPlanePixels {
                        src: &src_y,
                        deblocked: &deblocked_y,
                        cur: lr_cur_y,
                        stride,
                    }]
                } else {
                    vec![
                        LrPlanePixels {
                            src: &src_y,
                            deblocked: &deblocked_y,
                            cur: lr_cur_y,
                            stride,
                        },
                        LrPlanePixels {
                            src: &src_u,
                            deblocked: &deblocked_u,
                            cur: lr_cur_u,
                            stride,
                        },
                        LrPlanePixels {
                            src: &src_v,
                            deblocked: &deblocked_v,
                            cur: lr_cur_v,
                            stride,
                        },
                    ]
                };
                #[cfg_attr(not(feature = "zenpsy"), allow(unused_mut))]
                let mut outcome = {
                    #[cfg(feature = "zenpsy")]
                    let saved = if psy.as_deref().is_none_or(|o| o.cdef_blocks_changed == 0) {
                        resumed_lr.take()
                    } else {
                        None
                    };
                    #[cfg(not(feature = "zenpsy"))]
                    let saved: Option<aom_dsp::restore::pick::LrSearchOutcome> = None;
                    if let Some(saved) = saved {
                        saved
                    } else {
                        pick_filter_restoration_pulse(
                            &LrSearchInput {
                                planes,
                                crop_width: enc_w as i32,
                                crop_height: h as i32,
                                ss_x: cfg.ss_x,
                                ss_y: cfg.ss_y,
                                bit_depth: i32::from(bd),
                                highbd: bd > 8,
                                rdmult: i64::from(rdmult),
                                dc_quant_qtx: i32::from(av1_dc_quant_qtx(qindex, 0, bd)),
                                mib_size_log2: mib_size_log2 as i32,
                                mi_rows,
                                mi_cols,
                                // `av1_pick_filter_restoration` walks tiles outer / SBs inner and
                                // resets the per-RU delta-coding references at every tile start, so
                                // the spans must be the REAL ones.
                                tile_sb_rows: (0..n_tile_rows)
                                    .map(|t| {
                                        (
                                            p.tile_info.row_start_sb[t],
                                            p.tile_info.row_start_sb[t + 1],
                                        )
                                    })
                                    .collect(),
                                tile_sb_cols: (0..n_tile_cols)
                                    .map(|t| {
                                        (
                                            p.tile_info.col_start_sb[t],
                                            p.tile_info.col_start_sb[t + 1],
                                        )
                                    })
                                    .collect(),
                                wiener_restore_cost: wiener_cost,
                                sgrproj_restore_cost: sgrproj_cost,
                                switchable_restore_cost: switchable_cost,
                                threads: n_workers,
                                sf: if !allintra {
                                    let mut sf = crate::speed_features::lr_search_sf_good(
                                        speed,
                                        qindex,
                                        enc_w,
                                        h,
                                        sct.allow_screen_content_tools,
                                    );
                                    if let Some(decode) = low_complexity_decode {
                                        decode.apply_restoration(&mut sf);
                                    }
                                    sf
                                } else {
                                    crate::speed_features::lr_search_sf_allintra(
                                        speed,
                                        qindex,
                                        enc_w,
                                        h,
                                        sct.allow_screen_content_tools,
                                    )
                                },
                            },
                            stop,
                        )
                        .map_err(KeyFrameError::Cancelled)?
                    }
                };
                #[cfg(feature = "zenpsy")]
                if save_ckpt {
                    saved_lr_outcome = Some(outcome.clone());
                }
                #[cfg(feature = "zenpsy")]
                if let Some(psy_ov) = psy.as_deref_mut()
                    && let Some(refiner) = psy_ov.filter_refiner.as_deref_mut()
                {
                    let changed = refiner.refine_lr(
                        &[src_y.as_slice(), src_u.as_slice(), src_v.as_slice()],
                        &[
                            deblocked_y.as_slice(),
                            deblocked_u.as_slice(),
                            deblocked_v.as_slice(),
                        ],
                        &[
                            lr_cur_y.as_slice(),
                            lr_cur_u.as_slice(),
                            lr_cur_v.as_slice(),
                        ],
                        stride,
                        &mut outcome,
                        qindex,
                        rdmult,
                    )?;
                    psy_ov.lr_units_changed = changed;
                }
                p.restoration.frame_restoration_type = outcome.frame_restoration_type;
                p.restoration.restoration_unit_size = [outcome.unit_size; 3];
                Some(outcome)
            } else {
                None
            };

            #[cfg(feature = "zenpsy")]
            let skip_unchanged_now = skip_if_unchanged
                && psy
                    .as_deref()
                    .is_some_and(|o| o.cdef_blocks_changed == 0 && o.lr_units_changed == 0);
            #[cfg(not(feature = "zenpsy"))]
            let skip_unchanged_now = false;

            let reference = if keep_reference && !skip_unchanged_now {
                let deblocked = if deblocked_y.is_empty() {
                    [recon_y.as_slice(), recon_u.as_slice(), recon_v.as_slice()]
                } else {
                    [
                        deblocked_y.as_slice(),
                        deblocked_u.as_slice(),
                        deblocked_v.as_slice(),
                    ]
                };
                let cdef = &p.cdef;
                let do_cdef = cdef.cdef_bits != 0
                    || cdef.cdef_strengths[0] != 0
                    || cdef.cdef_uv_strengths[0] != 0;
                Some(
                    crate::inter_frame::RefFrame::from_reconstruction(
                        &p,
                        deblocked,
                        post_cdef.filter(|_| do_cdef),
                        lr_outcome.as_ref(),
                        stride,
                        (w, h),
                        (cfg.ss_x, cfg.ss_y),
                        bd,
                        stop,
                    )
                    .map_err(KeyFrameError::Cancelled)?,
                )
            } else {
                None
            };
            Ok((lr_outcome, reference))
        })();
        let (lr_outcome, reference) = finish_opt_stage(lr_res, lr_stage_handle)?;

        #[cfg(feature = "zenpsy")]
        let saved_recon_for_ckpt = if save_ckpt {
            Some((recon_y.clone(), recon_u.clone(), recon_v.clone()))
        } else {
            None
        };

        #[cfg(feature = "zenpsy")]
        if skip_if_unchanged
            && psy
                .as_deref()
                .is_some_and(|o| o.cdef_blocks_changed == 0 && o.lr_units_changed == 0)
        {
            let pack_stage = stages_state
                .as_mut()
                .map(|(st, keys)| st.begin(keys[4].take().expect("pack phase started once")));
            return finish_opt_stage(
                Ok(EncodedKeyFrame {
                    unit: Vec::new(),
                    reference: None,
                    context: None,
                }),
                pack_stage,
            );
        }

        phase_mark!("pack2");
        let pack_stage = stages_state
            .as_mut()
            .map(|(st, keys)| st.begin(keys[4].take().expect("pack phase started once")));
        let pack_res = (|| -> Result<EncodedKeyFrame, KeyFrameError> {
            let stop: Option<&dyn how_far::Pulse> =
                pack_stage.as_ref().map(|s| s as &dyn how_far::Pulse);
            // ---- phase 2: the real pack over the already-picked trees -------------
            // `av1_pack_bitstream` seeds a SECOND fresh tile context from `cm->fc` and
            // re-writes every symbol, now with the FINAL `tx_mode`. `search_tx_mode_is
            // _select` keeps the tx-size CDF adapting exactly as the search's did even
            // when the flip removed the coded symbol (KB-42).
            let pack_cfg = PackCfg {
                tx_mode_is_select: p.tx_mode_select,
                // The FINAL header bit, after `av1_encode_frame`'s flip. When the search
                // ran with IntraBC allowed but no block took it, this is false while
                // `search_allow_intrabc` stays true — which is exactly the asymmetry
                // `PackCfg::search_allow_intrabc` exists for (KB-41 root #8): the writer
                // codes no `use_intrabc` symbol, and the pack still adapts `kf.intrabc`
                // with the symbol C's `update_stats` adapted during the search.
                allow_intrabc: p.allow_intrabc,
                ..phase1_pack_cfg
            };
            // The repack's re-encodes must see the SAME recon the phase-1 winner walk
            // produced — seeding from `src` left source pixels where replayed leaves
            // never wrote their reconstruction, and an IntraBC leaf whose DV landed on
            // such a region read `src` instead of the coded recon (residual collapses
            // to 0 -> eob 0 -> a false skip_txfm flip on re-encode). Phase-2 encodes
            // re-derive identical content at their own positions, so mutating the
            // phase-1 buffer in place is sound; nothing reads `recon_*` after this.
            let mut recon2_y = recon_y;
            let mut recon2_u = recon_u;
            let mut recon2_v = recon_v;
            let lr_restores = lr_outcome.as_ref().is_some_and(|o| {
                o.frame_restoration_type
                    .iter()
                    .any(|&t| t != LR_RESTORE_NONE)
            });
            // An all-NONE restoration outcome codes no LR symbols at all, so it takes
            // the same path as restoration-off.
            let lr_pack = lr_restores.then(|| {
                let outcome = lr_outcome.as_ref().expect("lr_restores implies an outcome");
                LrPackParams {
                    cfg: LrFrameConfig {
                        frame_restoration_type: outcome.frame_restoration_type,
                        unit_size: [outcome.unit_size; 3],
                        crop_width: enc_w as i32,
                        crop_height: h as i32,
                        superres_denom: 0,
                    },
                    units: [&outcome.units[0], &outcome.units[1], &outcome.units[2]],
                    num_planes: cfg.num_planes(),
                }
            });
            let mut tile_payloads: Vec<Vec<u8>> = Vec::with_capacity(tile_grid.len());
            tile_payloads.resize_with(tile_grid.len(), Vec::new);
            let mut context = None;
            if n_workers <= 1 {
                for (tile_idx, &(r0, c0, r1, c1, n_tr, n_tc)) in tile_grid.iter().enumerate() {
                    env.tile_row_start = r0;
                    env.tile_col_start = c0;
                    env.tile_row_end = r1;
                    env.tile_col_end = c1;
                    // This tile's slice of the frame-raster trees, in the tile-local
                    // raster order `pack_tile_from_trees_lr` indexes by.
                    let (sb_r0, sb_c0) = (r0 / sb_mi, c0 / sb_mi);
                    let mut tile_trees: Vec<SbTree> = (0..n_tr)
                        .flat_map(|r| (0..n_tc).map(move |c| (r, c)))
                        .map(|(r, c)| trees[((sb_r0 + r) * n_sb_x + sb_c0 + c) as usize].clone())
                        .collect();
                    let mut kf_tile = KfFrameContext::default_for_qindex(qindex);
                    let mut enc = OdEcEnc::new();
                    if let Some(s) = stop {
                        s.check().map_err(KeyFrameError::Cancelled)?;
                    }
                    pack_tile_from_trees_lr_pulse(
                        &mut enc,
                        &env,
                        &pick_cfg,
                        &pack_cfg,
                        &mut kf_tile,
                        &mut recon2_y,
                        &mut recon2_u,
                        &mut recon2_v,
                        &mut tile_trees,
                        r0,
                        c0,
                        n_tr,
                        n_tc,
                        sb_mi,
                        sb_block,
                        cdef_pack.clone(),
                        lr_pack.as_ref(),
                        None,
                        stop,
                    )
                    .map_err(KeyFrameError::Cancelled)?;
                    tile_payloads[tile_idx] = enc.done().to_vec();
                    if keep_reference && tile_grid.len() == 1 {
                        context = Some(crate::inter_frame::PFrameContext::saved(
                            kf_tile,
                            crate::inter_costs::InterFrameCdfs::defaults(),
                        ));
                    }
                }
            } else {
                // Same row-band model as phase 1: the repack re-encodes each tile from
                // the source into recon2 with the same tile-bounded read footprint, so
                // disjoint `split_at_mut` bands of recon2 give sound `&mut` regions.
                let n_tr = n_tile_rows;
                let n_tc = n_tile_cols;
                let band_y: Vec<(usize, usize)> = (0..n_tr)
                    .map(|tr| {
                        let t = &tile_grid[tr * n_tc];
                        let end = if tr == n_tr - 1 {
                            recon2_y.len()
                        } else {
                            t.2 as usize * 4 * stride
                        };
                        (t.0 as usize * 4 * stride, end)
                    })
                    .collect();
                let band_uv: Vec<(usize, usize)> = (0..n_tr)
                    .map(|tr| {
                        let t = &tile_grid[tr * n_tc];
                        let end = if tr == n_tr - 1 {
                            recon2_u.len()
                        } else {
                            ((t.2 as usize * 4) >> cfg.ss_y) * stride
                        };
                        (((t.0 as usize * 4) >> cfg.ss_y) * stride, end)
                    })
                    .collect();
                let y_bands = split_row_bands(&mut recon2_y, &band_y);
                let u_bands = split_row_bands(&mut recon2_u, &band_uv);
                let v_bands = split_row_bands(&mut recon2_v, &band_uv);
                let workers = n_workers.min(n_tr);
                let env = &env;
                let pick_cfg = &pick_cfg;
                let pack_cfg = &pack_cfg;
                let tile_grid = tile_grid.as_slice();
                let band_y = band_y.as_slice();
                let band_uv = band_uv.as_slice();
                let src_y = src_y.as_slice();
                let src_u = src_u.as_slice();
                let src_v = src_v.as_slice();
                let trees = trees.as_slice();
                let cdef_pack = &cdef_pack;
                let lr_pack = lr_pack.as_ref();
                // Same dynamic band cursor as phase 1; `par::map_workers` is
                // std::thread::scope by default or the host's rayon pool under the
                // `rayon` feature. The three iterators hold `n_tr` bands apiece and
                // advance under one lock, so they exhaust together — `None` is the
                // fully-claimed condition, not an error.
                let bands = std::sync::Mutex::new((
                    y_bands.into_iter().enumerate(),
                    u_bands.into_iter(),
                    v_bands.into_iter(),
                ));
                let bands = &bands;
                let worker_results = aom_dsp::par::map_workers(workers, move |_w| {
                    let mut out: Vec<(usize, Vec<u8>)> = Vec::new();
                    loop {
                        let Some((tr, wy, wu, wv)) = ({
                            let mut g = bands.lock().unwrap_or_else(|p| p.into_inner());
                            let (y, u, v) = &mut *g;
                            match (y.next(), u.next(), v.next()) {
                                (Some((tr, wy)), Some(wu), Some(wv)) => Some((tr, wy, wu, wv)),
                                _ => None,
                            }
                        }) else {
                            break;
                        };
                        for tc in 0..n_tc {
                            let &(r0, c0, r1, c1, n_tr_s, n_tc_s) = &tile_grid[tr * n_tc + tc];
                            let env_w = crate::encode_sb::SbEncodeEnv {
                                stop: None,
                                tile_row_start: r0,
                                tile_col_start: c0,
                                tile_row_end: r1,
                                tile_col_end: c1,
                                base_y: band_y[tr].0,
                                base_uv: band_uv[tr].0,
                                src_y: &src_y[band_y[tr].0..],
                                src_u: &src_u[band_uv[tr].0..],
                                src_v: &src_v[band_uv[tr].0..],
                                ..*env
                            };
                            let (sb_r0, sb_c0) = (r0 / sb_mi, c0 / sb_mi);
                            let mut tile_trees: Vec<SbTree> = (0..n_tr_s)
                                .flat_map(|r| (0..n_tc_s).map(move |c| (r, c)))
                                .map(|(r, c)| {
                                    trees[((sb_r0 + r) * n_sb_x + sb_c0 + c) as usize].clone()
                                })
                                .collect();
                            let mut kf_tile = KfFrameContext::default_for_qindex(qindex);
                            let mut enc = OdEcEnc::new();
                            pack_tile_from_trees_lr_pulse(
                                &mut enc,
                                &env_w,
                                pick_cfg,
                                pack_cfg,
                                &mut kf_tile,
                                &mut wy[..],
                                &mut wu[..],
                                &mut wv[..],
                                &mut tile_trees,
                                r0,
                                c0,
                                n_tr_s,
                                n_tc_s,
                                sb_mi,
                                sb_block,
                                cdef_pack.clone(),
                                lr_pack,
                                None,
                                stop,
                            )?;
                            out.push((tr * n_tc + tc, enc.done().to_vec()));
                        }
                    }
                    Ok::<_, enough::StopReason>(out)
                });
                for tile_results in worker_results {
                    for (tile_idx, payload) in tile_results.map_err(KeyFrameError::Cancelled)? {
                        tile_payloads[tile_idx] = payload;
                    }
                }
            }

            phase_mark!("assemble");
            // ---- temporal unit ----------------------------------------------------
            if let Some(path) = aom_dsp::trace::hdr_dump_path() {
                std::fs::write(path, format!("{p:#?}")).ok();
            }
            let frame_obu = if tile_payloads.len() == 1 {
                assemble_obu_frame_single_tile(&p, tiles_log2, &tile_payloads[0], false, 0)
            } else {
                // Multi-tile, `num_tg == 1`: one `OBU_FRAME` carrying all tiles in a
                // single tile group, with `context_update_tile_id` and
                // `tile_size_bytes_minus_1` overwritten from the real tile sizes
                // (`write_tile_obu_size`, bitstream.c:4053/4068) — the derived form, no
                // header bytes spliced from anywhere.
                wrap_obu(
                    OBU_FRAME,
                    &assemble_multitile_frame_obu_payload_derived(&p, &tile_payloads),
                )
            };
            let td = temporal_delimiter_obu();
            let seq_obu = sequence_header_obu(&seq);
            let mut out = Vec::with_capacity(td.len() + seq_obu.len() + frame_obu.len());
            out.extend_from_slice(&td);
            out.extend_from_slice(&seq_obu);
            out.extend_from_slice(&frame_obu);
            Ok(EncodedKeyFrame {
                unit: out,
                reference: reference.map(|reference| (p, reference)),
                context,
            })
        })();
        let packed = finish_opt_stage(pack_res, pack_stage)?;
        #[cfg(feature = "zenpsy")]
        if let Some((ckpt_recon_y, ckpt_recon_u, ckpt_recon_v)) = saved_recon_for_ckpt
            && let Some(psy_ov) = psy
        {
            psy_ov.checkpoint_out = Some(PostFilterCheckpoint {
                trees,
                recon_y: ckpt_recon_y,
                recon_u: ckpt_recon_u,
                recon_v: ckpt_recon_v,
                deblocked_y,
                deblocked_u,
                deblocked_v,
                mi_grid,
                p_pre_cdef: p_pre_cdef_snap.expect("saved when save_ckpt is true"),
                cdef_res: saved_cdef_res,
                lr_outcome: saved_lr_outcome,
                qindex,
                rdmult,
            });
        }
        Ok(packed)
    })();
    use how_far::Complete;
    match stages_state {
        Some((stages, _)) => stages.complete(frame_result),
        None => frame_result,
    }
}

/// Split a plane into one disjoint `&mut` band per `(start, end)` element
/// range — the row-tile threading primitive. Bounds must be ascending and
/// non-overlapping (tile rows partition the plane); any padded tail past the
/// last band is dropped, so a stray below-band write panics instead of
/// corrupting nothing.
fn split_row_bands<'a>(plane: &'a mut [u16], bounds: &[(usize, usize)]) -> Vec<&'a mut [u16]> {
    let mut bands = Vec::with_capacity(bounds.len());
    let mut rest = plane;
    let mut cursor = 0usize;
    for &(s, e) in bounds {
        debug_assert!(s >= cursor && e >= s, "band bounds must be ascending");
        let (_, tail) = rest.split_at_mut(s - cursor);
        let (band, tail2) = tail.split_at_mut(e - s);
        bands.push(band);
        rest = tail2;
        cursor = e;
    }
    bands
}

/// `av1_superres_downscale` for one tight plane (`w x h` samples) to `coded_w`
/// columns, height unchanged. bd8 takes libaom's OPTIMIZED scaler when the
/// encoder would (`use_opt`, all-planes-or-none) and the non-normative
/// `resize_plane` otherwise; bd10/12 always take `highbd_resize_plane`.
fn superres_downscale_plane(
    src: &[u16],
    w: usize,
    h: usize,
    coded_w: usize,
    bd: u8,
    use_opt: bool,
) -> Vec<u16> {
    if bd == 8 {
        let src_u8 = aom_dsp::lowbd::narrow_u16_to_u8(src);
        let out_u8 = if use_opt {
            crate::resize::optimized_downscale_plane_8bit(&src_u8, w, h, coded_w, h)
        } else {
            let mut out = vec![0u8; coded_w * h];
            crate::resize::resize_plane(
                &src_u8,
                h as i32,
                w as i32,
                w as i32,
                &mut out,
                h as i32,
                coded_w as i32,
                coded_w as i32,
            );
            out
        };
        let mut out = vec![0u16; coded_w * h];
        aom_dsp::lowbd::widen_u8_to_u16(&out_u8, &mut out);
        return out;
    }
    let mut out = vec![0u16; coded_w * h];
    crate::resize::highbd_resize_plane(
        src,
        h as i32,
        w as i32,
        w as i32,
        &mut out,
        h as i32,
        coded_w as i32,
        coded_w as i32,
        i32::from(bd),
    );
    out
}

/// Replay the per-superblock delta-q chain in TILE order with the per-tile
/// base reset (encodeframe.c:1232-1239 / bitstream.c:1745-1751): each SB's
/// qindex is `av1_adjust_q_from_delta_q_res(res, prev, curr)`, a deadzone
/// rounding against the PREVIOUS superblock's, so the order is load-bearing.
/// Returns the per-SB qindex in FRAME raster and whether any SB moved off the
/// base (`cpi->deltaq_used`).
fn replay_sb_qindex_tile_order(
    tile_grid: &[(i32, i32, i32, i32, i32, i32)],
    n_sb_x: i32,
    sb_mi: i32,
    base_qindex: i32,
    mut sb_qindex: impl FnMut(i32, i32, i32) -> i32,
) -> (Vec<i32>, bool) {
    let n_sb = tile_grid
        .iter()
        .map(|t| (t.4 * t.5) as usize)
        .sum::<usize>();
    let mut per_sb = vec![base_qindex; n_sb];
    let mut used = false;
    for &(mi_row_start, mi_col_start, _, _, n_sb_rows, n_sb_cols) in tile_grid {
        let mut running = base_qindex;
        let (sb_row0, sb_col0) = (mi_row_start / sb_mi, mi_col_start / sb_mi);
        for r in 0..n_sb_rows {
            for c in 0..n_sb_cols {
                let adj = sb_qindex(mi_row_start + r * sb_mi, mi_col_start + c * sb_mi, running);
                used |= adj != base_qindex;
                running = adj;
                per_sb[((sb_row0 + r) * n_sb_x + sb_col0 + c) as usize] = adj;
            }
        }
    }
    (per_sb, used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn num_bits_matches_init_seq_coding_tools() {
        // seq->num_bits_width = (max > 1) ? get_msb(max - 1) + 1 : 1.
        assert_eq!(num_bits_for_dim(1), 1);
        assert_eq!(num_bits_for_dim(2), 1);
        assert_eq!(num_bits_for_dim(64), 6);
        assert_eq!(num_bits_for_dim(65), 7);
        assert_eq!(num_bits_for_dim(128), 7);
        assert_eq!(num_bits_for_dim(96), 7);
        assert_eq!(num_bits_for_dim(1920), 11);
    }

    #[test]
    fn profile_rules() {
        let mk = |bd, mono, ss_x, ss_y| {
            KeyFrameConfig::allintra_speed0(64, 64, bd, mono, ss_x, ss_y, 32).profile()
        };
        assert_eq!(mk(8, true, 1, 1), 0);
        assert_eq!(mk(8, false, 1, 1), 0);
        assert_eq!(mk(8, false, 0, 0), 1);
        assert_eq!(mk(10, false, 0, 0), 1);
        assert_eq!(mk(8, false, 1, 0), 2); // 4:2:2
        assert_eq!(mk(12, false, 1, 1), 2);
    }

    #[test]
    fn single_tile_grid_for_small_frames() {
        let t = derive_tile_info(mi_dim(64), mi_dim(64), 4, 0, 0);
        assert_eq!((t.log2_cols, t.log2_rows), (0, 0));
        assert_eq!((t.cols, t.rows), (1, 1));
        assert_eq!(t.col_start_sb[1], 1);
        assert_eq!(t.row_start_sb[1], 1);
    }

    #[test]
    fn temporal_delimiter_is_the_two_canonical_bytes() {
        // obu_type 2 << 3 | has_size_field << 1 == 0x12, then a 0-length leb128.
        assert_eq!(temporal_delimiter_obu(), vec![0x12, 0x00]);
    }
}
