//! INTER-ENCODE chunk 2, sub-step 2a: encode-side reference management +
//! low-delay P frame-header VALUE derivation.
//!
//! Two pieces the inter-encode skeleton needs before any P tile can be coded:
//!
//! 1. [`RefFrame`] — the encode-side stored reference (frame 0's reconstructed,
//!    border-extended Y/U/V + order_hint). Shape mirrors the decoder's
//!    `aom_decode::RefFrame` (planes + strides + crop dims + order_hint) so the
//!    inter predictor ([`aom_dsp::inter::build_inter_predictor`], sub-step 2e) reads
//!    it exactly as the decoder does.
//!
//! 2. [`derive_lowdelay_p_frame_header`] — DERIVE (not parse) the
//!    [`FrameHeaderObu`] for the INTER-ENCODE-ROADMAP §3 low-delay P (frame 1 →
//!    frame 0). The KEY path bootstraps its header by re-parsing the reference
//!    stream (`aom-bench`'s `port_encode`); the P path must derive the values
//!    from the sequence header + the §3 config. The recon-DEPENDENT tail
//!    (loop-filter levels, CDEF) is derived once the P recon exists (sub-step
//!    2f) and is passed in here; every other field is derived from the config.
//!
//! Values verified against a real `aomenc --end-usage=q --lag-in-frames=0
//! --limit=2` frame-1 header (bd8 4:2:0 64x64 cq60): `frame_type=INTER(1)`,
//! `order_hint=1`, `error_resilient_mode=0`, `primary_ref_frame=PRIMARY_REF_NONE
//! (7)`, `frame_refs_short_signaling=0`, `ref_map_idx=[0;7]` (all point at
//! frame-0's slot 0), `refresh_frame_flags=0x02` (frame 1 writes its recon to
//! slot 1), `allow_high_precision_mv=0`, `interp_filter=EIGHTTAP_REGULAR(0)`
//! (the §3 config disables dual-filter / switchable), `switchable_motion_mode=0`,
//! `allow_ref_frame_mvs=0`, `reference_mode_select=0`, `skip_mode_allowed=0`,
//! `tx_mode_select=0` (TX_MODE_LARGEST), global-motion all identity. The prior
//! handoff's "interp_filter=SHARP, allow_high_precision_mv=1" note was WRONG for
//! this config (measured `0`/`false`).

use aom_dsp::entropy::dv_ref::TplField;
use aom_dsp::entropy::header::{
    CdefHeader, FrameHeaderObu, InterRefSignaling, LoopfilterHeader, SequenceHeaderObu,
};
use aom_dsp::entropy::motion_field::MvRefCell;
use aom_dsp::entropy::partition::KfFrameContext;

use crate::inter_costs::InterFrameCdfs;

/// Author the sequence header for the single-reference low-delay video path.
/// The frame dimensions, sample format and filter controls come from `cfg`.
/// The low-delay envelope uses order hints and disables masked compound,
/// inter-intra compound, warped motion and temporal reference MVs.
pub fn derive_lowdelay_video_sequence_header(
    cfg: &crate::key_frame::KeyFrameConfig,
    fps: f64,
) -> SequenceHeaderObu {
    let mut seq = crate::key_frame::derive_sequence_header(cfg);
    seq.still_picture = false;
    seq.reduced_still_picture_hdr = false;
    seq.seq_header.reduced_still_picture_hdr = false;
    seq.seq_header.enable_order_hint = true;
    // GOOD disables distance-weighted compound from speed 1 and clears
    // the sequence flag in av1_set_speed_features_framesize_independent.
    seq.seq_header.enable_dist_wtd_comp = cfg.cpu_used == 0;
    // DEFAULT_EXPLICIT_ORDER_HINT_BITS (encoder.c).
    seq.seq_header.order_hint_bits_minus_1 = 6;
    seq.seq_header.enable_restoration = cfg.enable_restoration;
    let level = crate::seq_level::seq_header_seq_level_idx(
        seq.seq_header.max_frame_width,
        seq.seq_header.max_frame_height,
        fps,
        crate::seq_level::SEQ_LEVEL_MAX,
    );
    seq.seq_level_idx = [level; 32];
    seq
}

/// `PRIMARY_REF_NONE` (av1/common/enums.h): no reference frame supplies the
/// entropy-context / loop-filter-delta primer — the P uses default CDFs.
pub const PRIMARY_REF_NONE: i32 = 7;

/// `EIGHTTAP_REGULAR` interpolation filter (av1/common/filter.h).
pub const EIGHTTAP_REGULAR: i32 = 0;

const SWITCHABLE_INTERP_FILTER: i32 = 4;

/// `HIGH_PRECISION_MV_QTHRESH` (av1/encoder/mv_prec.h): a frame codes
/// `allow_high_precision_mv` iff its `base_qindex` is below this (and integer-MV
/// is not forced).
pub const HIGH_PRECISION_MV_QTHRESH: i32 = 128;

/// The encode-side stored reference frame: frame 0's reconstructed, filtered,
/// border-extended planes + its order_hint. Shape mirrors the decoder's
/// `aom_decode::RefFrame` (lib.rs) so [`aom_dsp::inter::build_inter_predictor`] reads
/// it identically. The recon buffers/strides stay SB/mi-aligned; `width*` /
/// `height*` carry the post-superres VISIBLE (crop) dims used for MC edge
/// replication.
#[derive(Clone, Debug)]
pub struct RefFrame {
    pub y: Vec<u16>,
    pub u: Vec<u16>,
    pub v: Vec<u16>,
    pub stride: usize,
    pub stride_uv: usize,
    /// Plane VISIBLE (crop) dims for MC edge replication — coded post-superres
    /// VISIBLE dims, NOT SB/mi extent.
    pub width: usize,
    pub height: usize,
    pub width_uv: usize,
    pub height_uv: usize,
    pub order_hint: i32,
}

impl RefFrame {
    /// Build a reference from reconstructed, border-extended planes + strides +
    /// crop dims + order_hint. Callers pass the FILTERED recon (post loop-filter
    /// / CDEF / restoration), i.e. what the decoder stores as the reference.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        y: Vec<u16>,
        u: Vec<u16>,
        v: Vec<u16>,
        stride: usize,
        stride_uv: usize,
        width: usize,
        height: usize,
        width_uv: usize,
        height_uv: usize,
        order_hint: i32,
    ) -> Self {
        RefFrame {
            y,
            u,
            v,
            stride,
            stride_uv,
            width,
            height,
            width_uv,
            height_uv,
            order_hint,
        }
    }

    /// Complete the in-loop filters and keep the visible samples for motion
    /// compensation. The predictor extends each visible edge as needed.
    pub(crate) fn from_reconstruction(
        header: &FrameHeaderObu,
        deblocked: [&[u16]; 3],
        post_cdef: Option<[Vec<u16>; 3]>,
        restoration: Option<&aom_dsp::restore::pick::LrSearchOutcome>,
        stride: usize,
        (width, height): (usize, usize),
        (ss_x, ss_y): (usize, usize),
        bd: u8,
        stop: Option<&dyn how_far::Pulse>,
    ) -> Result<Self, enough::StopReason> {
        use aom_dsp::entropy::lr::{LrFrameConfig, RESTORE_NONE};
        use aom_dsp::restore::frame::{LrPlaneInput, loop_restoration_filter_frame_pulse};

        let (width_uv, height_uv) = if header.num_planes == 1 {
            (0, 0)
        } else {
            ((width + ss_x) >> ss_x, (height + ss_y) >> ss_y)
        };
        let dims = [
            (width, height),
            (width_uv, height_uv),
            (width_uv, height_uv),
        ];
        let optimized_lr = post_cdef.is_none();
        let has_restoration =
            restoration.filter(|r| r.frame_restoration_type.iter().any(|&t| t != RESTORE_NONE));
        // Restoration reads across stripes using the padded stride. Compact
        // all planes only after it has finished.
        let mut planes = match (post_cdef, has_restoration) {
            (Some(planes), _) => planes,
            (None, Some(_)) => deblocked.map(<[u16]>::to_vec),
            (None, None) => {
                let [y, u, v] = std::array::from_fn(|plane| {
                    let (w, h) = dims[plane];
                    (0..h)
                        .flat_map(|row| &deblocked[plane][row * stride..row * stride + w])
                        .copied()
                        .collect()
                });
                return Ok(Self::new(
                    y,
                    u,
                    v,
                    width,
                    width_uv,
                    width,
                    height,
                    width_uv,
                    height_uv,
                    header.prefix.order_hint,
                ));
            }
        };
        if let Some(lr) = has_restoration {
            let cfg = LrFrameConfig {
                frame_restoration_type: lr.frame_restoration_type,
                unit_size: [lr.unit_size; 3],
                crop_width: width as i32,
                crop_height: height as i32,
                superres_denom: 0,
            };
            let mut inputs: smallvec::SmallVec<[LrPlaneInput<'_>; 3]> = planes
                .iter_mut()
                .zip(deblocked)
                .enumerate()
                .take(header.num_planes)
                .map(|(plane, (cur, deblocked))| LrPlaneInput {
                    cur,
                    deblocked,
                    stride,
                    units: &lr.units[plane],
                })
                .collect();
            loop_restoration_filter_frame_pulse(
                &mut inputs,
                &cfg,
                ss_x,
                ss_y,
                i32::from(bd),
                optimized_lr,
                stop,
            )?;
        }
        for (plane, (w, h)) in planes.iter_mut().zip(dims) {
            for row in 0..h {
                plane.copy_within(row * stride..row * stride + w, row * w);
            }
            plane.truncate(w * h);
            plane.shrink_to_fit();
        }
        let [y, u, v] = planes;
        Ok(Self::new(
            y,
            u,
            v,
            width,
            width_uv,
            width,
            height,
            width_uv,
            height_uv,
            header.prefix.order_hint,
        ))
    }
}

/// Active prediction references indexed by LAST through ALTREF.
pub type PredictionReferences<'a> = [Option<&'a RefFrame>; 7];

/// The per-P inputs [`derive_lowdelay_p_frame_header`] needs beyond the sequence
/// template. All are derived from the §3 config + the encode-side ref
/// bookkeeping — none are parsed from a reference stream.
#[derive(Clone, Debug)]
pub struct LowDelayPHeaderParams {
    /// The coded frame `base_qindex` (`aom_encode::rc::base_qindex_lowdelay_p_from_cq`).
    pub base_qindex: i32,
    /// Display / decode order hint of this P (frame index; 1 for the first P).
    pub order_hint: i32,
    /// `get_refresh_frame_flags` (encode_strategy.c): the ref-buffer slot(s) this
    /// P refreshes. For the 2-frame low-delay clip: `0x02` (slot 1; frame 0 —
    /// the KEY — populated all 8 slots with `refresh_frame_flags=0xff`).
    pub refresh_frame_flags: i32,
    /// `remapped_ref_idx[LAST..ALTREF]` = the map slot each ref points at. For the
    /// 2-frame low-delay clip every ref resolves to frame 0's slot 0 → `[0; 7]`.
    pub ref_map_idx: [i32; 7],
    /// `disable_cdf_update` (`--cdf-update-mode==0`).
    pub disable_cdf_update: bool,
    /// `reduced_tx_set_used` (`--reduced-tx-type-set`).
    pub reduced_tx_set_used: bool,
    /// Initial interpolation filter. The GOOD tile search starts in switchable
    /// mode and finalizes the value from the winning inter blocks.
    pub interp_filter: i32,
    /// The recon-DEPENDENT loop-filter header (levels + deltas), derived from the
    /// P recon by the loop-filter-level search (sub-step 2f). Carries
    /// `mode_ref_delta_enabled` + `ref_deltas`/`mode_deltas`.
    pub loopfilter: LoopfilterHeader,
    /// The recon-DEPENDENT CDEF header (off in the §3 envelope).
    pub cdef: CdefHeader,
}

/// Derive the [`FrameHeaderObu`] for the §3 low-delay P (frame 1 → frame 0),
/// given the sequence-header-derived template `seq_cfg` (the SAME template the
/// KEY path builds before `read_uncompressed_header` — carrying prefix seq
/// fields, `frame_size`, `tile_info`, `num_planes`, `separate_uv_delta_q`,
/// `restoration.enable/ss`, `film_grain_params_present`, and the KF loop-filter
/// deltas) plus the per-P [`LowDelayPHeaderParams`].
///
/// The header is DERIVED, not parsed: every field is set from the config /
/// sequence header / ref bookkeeping. The result feeds
/// [`crate::obu_assemble::assemble_obu_frame_single_tile`] +
/// [`aom_dsp::entropy::header::write_frame_header_obu`] to serialize a byte-exact P
/// frame header.
pub fn derive_lowdelay_p_frame_header(
    seq_cfg: &FrameHeaderObu,
    p: &LowDelayPHeaderParams,
) -> FrameHeaderObu {
    let identity = crate::global_motion::IDENTITY_HEADER;
    let enable_order_hint = seq_cfg.prefix.enable_order_hint;
    // `frame_might_allow_ref_frame_mvs` = `enable_ref_frame_mvs && enable_order_hint`
    // — the seq template does not carry `enable_ref_frame_mvs` directly, so it is
    // folded into `might_allow_ref_frame_mvs` by the caller (mirrors the decoder's
    // frame.rs seeding). The §3 config keeps ref-frame-mvs off, so it is false.
    let might_allow_ref_frame_mvs = seq_cfg.might_allow_ref_frame_mvs;
    let might_allow_warped_motion = seq_cfg.might_allow_warped_motion;

    let mut out = seq_cfg.clone();

    // --- prefix (frame-type + inter order/ref bookkeeping) ---
    out.prefix.frame_type = 1; // INTER_FRAME
    out.prefix.show_frame = true;
    // A shown non-KEY frame infers `showable_frame = frame_type != KEY_FRAME`
    // (spec 5.9.2); for INTER this is true.
    out.prefix.showable_frame = true;
    out.prefix.error_resilient_mode = false;
    out.prefix.disable_cdf_update = p.disable_cdf_update;
    out.refresh_frame_context_disabled = p.disable_cdf_update;
    out.prefix.allow_screen_content_tools = false;
    out.prefix.cur_frame_force_integer_mv = false;
    out.prefix.order_hint = p.order_hint;
    out.prefix.primary_ref_frame = PRIMARY_REF_NONE;
    out.prefix.refresh_frame_flags = p.refresh_frame_flags;
    // `frame_size_override_flag` is derived by the prefix writer as
    // `superres_upscaled_{w,h} != max_frame_{w,h}` — for a frame at max size (no
    // resize) these must be the max dims so the flag codes 0.
    out.prefix.superres_upscaled_width = out.prefix.max_frame_width;
    out.prefix.superres_upscaled_height = out.prefix.max_frame_height;

    // --- top-level inter body ---
    out.allow_screen_content_tools = false;
    out.superres_scaled = false;
    out.allow_intrabc = false;
    out.inter_ref = InterRefSignaling {
        enable_order_hint,
        frame_refs_short_signaling: false,
        ref_map_idx: p.ref_map_idx,
        set_ref_frame_config: false,
        rtc_reference: [0; 7],
        rtc_ref_idx: [0; 7],
        number_spatial_layers: 1,
        frame_id_numbers_present_flag: false,
        frame_id_length: 0,
        current_frame_id: 0,
        ref_frame_id: [0; 8],
        delta_frame_id_length: 0,
    };
    out.cur_frame_force_integer_mv = false;
    // `av1_pick_and_set_high_precision_mv` (mv_prec.c): `use_hp = qindex <
    // HIGH_PRECISION_MV_QTHRESH`, gated off when `cur_frame_force_integer_mv`.
    out.allow_high_precision_mv =
        !out.cur_frame_force_integer_mv && p.base_qindex < HIGH_PRECISION_MV_QTHRESH;
    out.interp_filter = p.interp_filter;
    out.switchable_motion_mode = false;
    out.might_allow_ref_frame_mvs = might_allow_ref_frame_mvs;
    out.allow_ref_frame_mvs = false;

    // --- quant / delta-q ---
    out.quant.base_qindex = p.base_qindex;
    out.quant.y_dc_delta_q = 0;
    out.quant.u_dc_delta_q = 0;
    out.quant.u_ac_delta_q = 0;
    out.quant.v_dc_delta_q = 0;
    out.quant.v_ac_delta_q = 0;
    out.quant.using_qmatrix = false;
    out.delta_q.base_qindex = p.base_qindex;
    out.delta_q.allow_intrabc = false;
    out.delta_q.delta_q_present = false;
    out.delta_q.delta_q_res = 1;
    out.delta_q.delta_lf_present = false;
    out.delta_q.delta_lf_res = 1;
    out.delta_q.delta_lf_multi = false;

    // --- segmentation (off) ---
    out.segmentation.enabled = false;

    // --- lossless / recon-dependent loop-filter + CDEF (from sub-step 2f) ---
    out.coded_lossless = false;
    out.all_lossless = false;
    out.loopfilter = p.loopfilter;
    out.loopfilter.allow_intrabc = false;
    out.cdef = p.cdef;
    out.cdef.allow_intrabc = false;
    // Restoration enable and geometry come from seq_cfg. The tile search
    // fills in the frame types and unit sizes if restoration is enabled.
    out.restoration.allow_intrabc = false;

    // --- mode / tx tail ---
    out.tx_mode_select = false; // TX_MODE_LARGEST
    out.reference_mode_select = false; // SINGLE_REFERENCE
    out.skip_mode_allowed = false;
    out.skip_mode_flag = false;
    out.might_allow_warped_motion = might_allow_warped_motion;
    out.allow_warped_motion = false;
    out.reduced_tx_set_used = p.reduced_tx_set_used;
    out.global_motion = [identity; 7];
    out.ref_global_motion = [identity; 7];

    // Resolve the SINGLE-TILE layout (`tiles_log2 == 0` envelope): the seq
    // template carries only the tile LIMITS (from `tile_limits`); the coded tile
    // info the writer reads is the resolved uniform single tile. `read_uncompressed
    // _header` resolves this on the KEY path; the P path derives it. Multi-tile is
    // out of the single-tile envelope (asserted by the OBU assembler).
    out.tile_info.uniform_spacing = true;
    out.tile_info.log2_cols = 0;
    out.tile_info.log2_rows = 0;
    out.tile_info.cols = 1;
    out.tile_info.rows = 1;

    // tile_info LIMITS, num_planes, separate_uv_delta_q, frame_size,
    // film_grain_params_present all inherited from seq_cfg.
    out
}

/// Convenience: the §3 low-delay-P ref bookkeeping for the 2-frame `[KEY, P]`
/// clip. Frame 0 (the KEY, `refresh_frame_flags=0xff`) populated all 8 ref
/// slots, so frame 1 references slot 0 (`ref_map_idx=[0; 7]`) and refreshes the
/// next slot (`refresh_frame_flags=0x02`). Generalizing beyond 2 frames needs
/// the full `get_refresh_frame_flags` / `get_ref_frame_map_idx` ref-buffer
/// manager (deferred; the 2-frame skeleton only ever refreshes slot 1).
pub const TWO_FRAME_P_REFRESH_FLAGS: i32 = 0x02;
pub const TWO_FRAME_P_REF_MAP_IDX: [i32; 7] = [0; 7];

/// Encode a shown key temporal unit and return its final header and a
/// reconstructed reference. The reconstruction includes the in-loop filters.
pub fn encode_lowdelay_key_with_reference(
    planes: crate::key_frame::KeyFramePlanes<'_>,
    cfg: &crate::key_frame::KeyFrameConfig,
    opts: &crate::key_frame::EncodeConfig<'_>,
    fps: f64,
    low_complexity_decode: bool,
) -> Result<(Vec<u8>, FrameHeaderObu, RefFrame), crate::key_frame::KeyFrameError> {
    use crate::key_frame::{KeyFrameError, encode_lowdelay_good_key_frame_impl};

    let encoded = encode_lowdelay_good_key_frame_impl(
        planes,
        cfg,
        opts,
        fps,
        low_complexity_decode,
        true,
        false,
        false,
        None,
        None,
    )?;
    let (header, reference) = encoded.reference.ok_or(KeyFrameError::InternalInvariant(
        "missing key reconstruction",
    ))?;
    Ok((encoded.unit, header, reference))
}

/// Search and pack the tile of a low-delay P frame. The input planes
/// are tightly packed and the reference is the previous filtered reconstruction.
/// The caller supplies the resolved frame header so the same search can be
/// driven by a Rust video encoder or a differential fixture. The postfilter
/// search writes its decisions back into the header.
#[allow(clippy::too_many_arguments)]
pub fn pack_lowdelay_p_tile(
    planes: crate::key_frame::KeyFramePlanes<'_>,
    dims: (usize, usize),
    subsampling: (usize, usize),
    bd: u8,
    reference: &RefFrame,
    header: &mut FrameHeaderObu,
    enable_filter_intra: bool,
    enable_intra_edge_filter: bool,
    previous_lf: &LoopfilterHeader,
    cpu_used: i32,
    enable_global_motion: bool,
    do_border_pad: bool,
    low_complexity_decode: Option<&crate::low_complexity_decode::FrameOverrides>,
) -> Vec<u8> {
    pack_lowdelay_p_pulse(
        planes,
        dims,
        subsampling,
        bd,
        reference,
        header,
        enable_filter_intra,
        enable_intra_edge_filter,
        previous_lf,
        cpu_used,
        enable_global_motion,
        do_border_pad,
        low_complexity_decode,
        false,
        None,
    )
    .unwrap_or_else(|_| unreachable!("a None stop token cannot cancel"))
    .0
}

/// Search and pack a displayed low-delay P tile, optionally retaining the
/// filtered reconstruction for future frames.
pub fn pack_lowdelay_p(
    planes: crate::key_frame::KeyFramePlanes<'_>,
    dims: (usize, usize),
    subsampling: (usize, usize),
    bd: u8,
    reference: &RefFrame,
    header: &mut FrameHeaderObu,
    enable_filter_intra: bool,
    enable_intra_edge_filter: bool,
    previous_lf: &LoopfilterHeader,
    cpu_used: i32,
    enable_global_motion: bool,
    do_border_pad: bool,
    low_complexity_decode: Option<&crate::low_complexity_decode::FrameOverrides>,
    keep_reference: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(Vec<u8>, Option<RefFrame>), enough::StopReason> {
    crate::with_stop_pulse(stop, |pulse| {
        pack_lowdelay_p_pulse(
            planes,
            dims,
            subsampling,
            bd,
            reference,
            header,
            enable_filter_intra,
            enable_intra_edge_filter,
            previous_lf,
            cpu_used,
            enable_global_motion,
            do_border_pad,
            low_complexity_decode,
            keep_reference,
            pulse,
        )
    })
}

/// [`pack_lowdelay_p`] with a cooperative [`how_far::Pulse`] token.
pub fn pack_lowdelay_p_pulse(
    planes: crate::key_frame::KeyFramePlanes<'_>,
    dims: (usize, usize),
    (ss_x, ss_y): (usize, usize),
    bd: u8,
    reference: &RefFrame,
    header: &mut FrameHeaderObu,
    enable_filter_intra: bool,
    enable_intra_edge_filter: bool,
    previous_lf: &LoopfilterHeader,
    cpu_used: i32,
    enable_global_motion: bool,
    do_border_pad: bool,
    low_complexity_decode: Option<&crate::low_complexity_decode::FrameOverrides>,
    keep_reference: bool,
    stop: Option<&dyn how_far::Pulse>,
) -> Result<(Vec<u8>, Option<RefFrame>), enough::StopReason> {
    let mut references = [None; 7];
    references[0] = Some(reference);
    pack_lowdelay_p_with_context(
        planes,
        header,
        InterFrameSettings {
            dims,
            subsampling: (ss_x, ss_y),
            bd,
            cpu_used,
            sharpness: 0,
            enable_filter_intra,
            enable_intra_edge_filter,
            enable_global_motion,
            enable_obmc: false,
            enable_palette: true,
            do_border_pad,
        },
        InterFrameInput {
            references: &references,
            previous_lf,
            low_complexity_decode,
            keep_reference,
            stop,
            primary: None,
            lf_context: None,
            update_type: crate::rd::FrameUpdateType::Lf,
            frame_motion: None,
            lookahead: None,
            tx_type_probs: None,
        },
    )
    .map(|result| (result.tile, result.reference))
}

pub(crate) struct PFrameContext {
    kf: KfFrameContext,
    inter: InterFrameCdfs,
}

impl PFrameContext {
    pub(crate) fn motion_cdfs(&self) -> crate::inter_costs::MotionVectorCdfs {
        crate::inter_costs::MotionVectorCdfs {
            joints: self.inter.nmv_joints,
            components: self.inter.nmv_components,
        }
    }

    pub(crate) fn saved(mut kf: KfFrameContext, mut inter: InterFrameCdfs) -> Self {
        kf.reset_cdf_counters();
        // The tile writer restarts from the initial frame context and does
        // not emit the implied compound index. Its RD-only updates end here.
        inter.compound.average = aom_dsp::entropy::default_cdfs::DEFAULT_COMPOUND_IDX;
        inter.reset_cdf_counters();
        Self { kf, inter }
    }
}

pub(crate) struct PackedLowDelayP {
    pub(crate) tile: Vec<u8>,
    pub(crate) reference: Option<RefFrame>,
    pub(crate) context: Option<PFrameContext>,
    pub(crate) loopfilter_seed: LoopfilterHeader,
    pub(crate) stored_motion: Vec<MvRefCell>,
    pub(crate) tx_type_counts: Option<Box<crate::tx_type_probs::TxTypeTable>>,
    pub(crate) motion_stats: Option<crate::mv_precision::MotionStats>,
}

#[derive(Clone, Copy)]
pub(crate) struct ReferencePruning {
    pub(crate) single: u8,
    pub(crate) compound: u8,
    pub(crate) nearest: u8,
}

impl Default for ReferencePruning {
    fn default() -> Self {
        Self {
            single: u8::MAX,
            compound: u8::MAX,
            nearest: 0,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FrameMotionInput<'a> {
    pub(crate) side: [i8; 8],
    pub(crate) order_offsets: [i32; 8],
    pub(crate) reference_pruning: ReferencePruning,
    pub(crate) temporal: Option<TplField<'a>>,
    pub(crate) skip_mode_refs: Option<[i8; 2]>,
}

/// Geometry and encoder settings supplied by the caller.
pub(crate) struct InterFrameSettings {
    pub(crate) dims: (usize, usize),
    pub(crate) subsampling: (usize, usize),
    pub(crate) bd: u8,
    pub(crate) cpu_used: i32,
    pub(crate) sharpness: i32,
    pub(crate) enable_filter_intra: bool,
    pub(crate) enable_intra_edge_filter: bool,
    pub(crate) enable_global_motion: bool,
    pub(crate) enable_obmc: bool,
    pub(crate) enable_palette: bool,
    pub(crate) do_border_pad: bool,
}

/// References, lookahead statistics and options for one frame search.
pub(crate) struct InterFrameInput<'a> {
    pub(crate) references: &'a PredictionReferences<'a>,
    pub(crate) previous_lf: &'a LoopfilterHeader,
    pub(crate) low_complexity_decode: Option<&'a crate::low_complexity_decode::FrameOverrides>,
    pub(crate) keep_reference: bool,
    pub(crate) stop: Option<&'a dyn how_far::Pulse>,
    pub(crate) primary: Option<&'a PFrameContext>,
    pub(crate) lf_context: Option<crate::lf_search::InterFilterContext>,
    pub(crate) update_type: crate::rd::FrameUpdateType,
    pub(crate) frame_motion: Option<FrameMotionInput<'a>>,
    pub(crate) lookahead: Option<(
        &'a crate::tpl_model::TplParams,
        i32,
        crate::rd::LookaheadInterRdmult,
    )>,
    pub(crate) tx_type_probs: Option<&'a crate::tx_type_probs::TxTypeTable>,
}

pub(crate) fn pack_lowdelay_p_with_context(
    planes: crate::key_frame::KeyFramePlanes<'_>,
    header: &mut FrameHeaderObu,
    settings: InterFrameSettings,
    input: InterFrameInput<'_>,
) -> Result<PackedLowDelayP, enough::StopReason> {
    use crate::encode_intra::TrellisOptType;
    use crate::encode_sb::{DeltaQFrameCtx, SbEncodeEnv};
    use crate::intra_uv_rd::UvLoopPolicy;
    use crate::lf_search::{
        LfSearchFrame, build_lf_mi_grid, pick_inter_filter_level, skip_inter_luma_filter,
    };
    use crate::pack::{LrPackParams, pack_tile_from_trees_lr_pulse, pack_tile_lr_pulse};
    use crate::partition_pick::PickFrameCfg;
    use crate::rd::{EncMode, FrameUpdateType, TuneMetric, av1_compute_rd_mult_based_on_qindex};
    use crate::real_costs::derive_real_costs;
    use crate::speed_features::SpeedFeatures;
    use aom_dsp::entropy::enc::OdEcEnc;
    use aom_dsp::entropy::lr::{LrFrameConfig, RESTORE_NONE};
    use aom_dsp::quant::{Dequants, Quants, av1_build_quantizer, set_q_index};

    let InterFrameSettings {
        dims,
        subsampling: (ss_x, ss_y),
        bd,
        cpu_used,
        sharpness,
        enable_filter_intra,
        enable_intra_edge_filter,
        enable_global_motion,
        enable_obmc,
        enable_palette,
        do_border_pad,
    } = settings;
    let InterFrameInput {
        references,
        previous_lf,
        low_complexity_decode,
        keep_reference,
        stop,
        primary,
        lf_context,
        update_type,
        frame_motion,
        lookahead,
        tx_type_probs,
    } = input;
    let (w, h) = dims;
    let mono = header.num_planes == 1;
    let qindex = header.quant.base_qindex;
    // --- frame-1 source planes, strided + edge-extended (the KEY recipe) ---
    let mi_cols = ((w as i32 + 7) & !7) >> 2;
    let mi_rows = ((h as i32 + 7) & !7) >> 2;
    // The superblock size the STREAM declares. The §3 GOOD-mode shim codes
    // SB128 (libaom's speed-0 GOOD default), so a 64x128 frame is ONE
    // column-cropped 128x128 superblock — its root codes a gathered 2-way
    // partition symbol before the two visible 64x64 children. Driving the
    // walk at SB64 dropped that symbol (the original "two-superblock tile"
    // divergence); a 64x64 frame is degenerate (both walks code identical
    // symbols), which is why the single-SB gate matched either way.
    let (sb_block, sb_mi, sb_px) = if header.tile_info.mib_size_log2 == 5 {
        (15usize, 32i32, 128usize) // BLOCK_128X128
    } else {
        (12usize, 16i32, 64usize) // BLOCK_64X64
    };
    let (cw, ch) = if mono {
        (0, 0)
    } else {
        ((w + ss_x) >> ss_x, (h + ss_y) >> ss_y)
    };
    let n_sb_x = ((mi_cols + sb_mi - 1) / sb_mi).max(1);
    let n_sb_y = ((mi_rows + sb_mi - 1) / sb_mi).max(1);
    let sb_px_w = n_sb_x as usize * sb_px;
    let sb_px_h = n_sb_y as usize * sb_px;
    let stride = 320.max(sb_px_w + 4);
    let buf_h = (sb_px_h + 4).max(h + 4);
    let extend_plane = |dst: &mut [u16], pw: usize, ph: usize| {
        for row in 0..ph {
            let edge = dst[row * stride + pw - 1];
            for col in pw..stride {
                dst[row * stride + col] = edge;
            }
        }
        for row in ph..buf_h {
            dst.copy_within((ph - 1) * stride..ph * stride, row * stride);
        }
    };
    let mut src_y_strided = vec![0u16; stride * buf_h];
    for row in 0..h {
        src_y_strided[row * stride..row * stride + w]
            .copy_from_slice(&planes.y[row * w..row * w + w]);
    }
    extend_plane(&mut src_y_strided, w, h);
    let mut src_u_strided = vec![0u16; stride * buf_h];
    let mut src_v_strided = vec![0u16; stride * buf_h];
    if !mono {
        for row in 0..ch {
            src_u_strided[row * stride..row * stride + cw]
                .copy_from_slice(&planes.u[row * cw..row * cw + cw]);
            src_v_strided[row * stride..row * stride + cw]
                .copy_from_slice(&planes.v[row * cw..row * cw + cw]);
        }
        extend_plane(&mut src_u_strided, cw, ch);
        extend_plane(&mut src_v_strided, cw, ch);
    }

    // --- quantizer / costs / rdmult (P = LF_UPDATE, GOOD mode) ---
    let mut quants = Quants::zeroed();
    let mut deq = Dequants::zeroed();
    av1_build_quantizer(bd, 0, 0, 0, 0, 0, &mut quants, &mut deq, sharpness);
    let rows_y = set_q_index(&quants, &deq, qindex as usize, 0);
    let rows_u = set_q_index(&quants, &deq, qindex as usize, 1);
    let rows_v = set_q_index(&quants, &deq, qindex as usize, 2);
    let kf_init = || {
        primary.map_or_else(
            || KfFrameContext::default_for_qindex(qindex),
            |ctx| ctx.kf.clone(),
        )
    };
    let inter_init = || {
        let mut cdfs = primary.map_or_else(InterFrameCdfs::defaults, |ctx| ctx.inter.clone());
        cdfs.reference_order_offsets = frame_motion.map_or([0; 8], |motion| motion.order_offsets);
        cdfs
    };
    let mut kf_write = kf_init();
    let frame_real = derive_real_costs(&kf_write, enable_filter_intra, None);
    let boosted = matches!(update_type, FrameUpdateType::Gf | FrameUpdateType::Arf);
    let lookahead_rd = lookahead.map(|(_, _, rdmult)| rdmult);
    let rdmult = lookahead_rd.map_or_else(
        || {
            av1_compute_rd_mult_based_on_qindex(
                bd,
                update_type,
                qindex,
                TuneMetric::Psnr,
                EncMode::Good,
            )
        },
        |rd| rd.at_qindex(qindex, bd),
    );
    // One-pass GOOD enables objective delta-q on non-leaf frames with TPL
    // statistics, including the internal alternate references.
    let objective_deltaq = lookahead
        .filter(|_| update_type != FrameUpdateType::Lf)
        .and_then(|(tpl, index, _)| {
            let mut model = tpl.objective_delta_q(index, bd, qindex, sb_mi)?;
            model.inter_rdmult = lookahead_rd;
            Some(model)
        });
    let delta_q_present = objective_deltaq.as_ref().is_some_and(|model| {
        (0..n_sb_y)
            .any(|r| (0..n_sb_x).any(|c| model.sb_qindex(r * sb_mi, c * sb_mi, qindex) != qindex))
    });
    let delta_q_res = crate::tpl_model::OBJECTIVE_DELTA_Q_RES;
    header.delta_q.delta_q_present = delta_q_present;
    header.delta_q.delta_q_res = if delta_q_present { delta_q_res } else { 1 };

    // Start from the primary reference context or the spec defaults. The
    // frame-init cost tables derive from these CDFs and adapt through the pack
    // (pack_tile refreshes both per SB, INTERNAL_COST_UPD_SB).
    let search_interp_symbols = cpu_used > 0;
    let mut inter_cdfs = inter_init().with_interp_symbols(search_interp_symbols);
    inter_cdfs.tx_type_counts = tx_type_probs.map(|_| Box::new([[0; 16]; 19]));
    inter_cdfs.switchable_motion_mode = header.switchable_motion_mode;
    let skip_mode_refs = frame_motion.and_then(|motion| motion.skip_mode_refs);
    inter_cdfs.signal_skip_mode = skip_mode_refs.is_some();
    inter_cdfs.signal_reference_mode = skip_mode_refs.is_some();
    if cpu_used > 0 {
        inter_cdfs = inter_cdfs.search_reference_modes();
    }
    let frame_inter_costs = crate::inter_costs::derive_inter_mode_costs(&inter_cdfs);
    let interp_costs =
        crate::interp_rd::SwitchableInterpCosts::from_cdfs(&inter_cdfs.switchable_interp);

    let sf = SpeedFeatures::set_allintra(0, false, bd > 8);
    let mut pol = sf.tx_type_search_policy(false, 0);
    if (1..=3).contains(&cpu_used) {
        // MODE_EVAL parameters for intra prediction inside an inter frame.
        pol.coeff_opt_dist_threshold =
            crate::inter_rd::good_mode_coeff_threshold(cpu_used, update_type);
        pol.use_transform_domain_distortion = if boosted && cpu_used < 3 { 1 } else { 2 };
        pol.tx_domain_dist_threshold = 22026;
        pol.adaptive_txb_search_level = if cpu_used == 3 && !boosted { 3 } else { 2 };
        pol.skip_tx_search = true;
        pol.use_chroma_trellis_rd_mult = false;
        pol.intra_tx_size_init_depth_rect = 1;
        pol.prune_2d_txfm_mode = if cpu_used == 3 { 3 } else { 2 };
        pol.prune_tx_type_using_stats = u8::from(cpu_used >= 2 && w.min(h) >= 480);
    }
    let uv_lp = UvLoopPolicy::speed0_allintra();
    let global_motion = header.global_motion.map(|model| {
        let mut warp = aom_dsp::inter::warp::WarpedMotionParams {
            wmtype: model.wmtype,
            wmmat: model.wmmat,
            ..Default::default()
        };
        if warp.wmtype > crate::global_motion::TRANSLATION {
            aom_dsp::inter::warp::get_shear_params(&mut warp);
        }
        warp
    });
    let env = SbEncodeEnv {
        ref_frame: Some(references),
        do_border_pad,
        stop,
        sb_size: sb_block,
        mi_rows,
        mi_cols,
        // `cm->width`/`cm->height` — the TRUE crop (KB-28).
        frame_width: w as i32,
        frame_height: h as i32,
        tile_row_start: 0,
        tile_col_start: 0,
        tile_row_end: 1 << 16,
        tile_col_end: 1 << 16,
        monochrome: mono,
        ss_x,
        ss_y,
        bd,
        lossless: false,
        reduced_tx_set_used: header.reduced_tx_set_used,
        disable_edge_filter: !enable_intra_edge_filter,
        filter_type: 0,
        stride,
        src_y: &src_y_strided,
        src_u: &src_u_strided,
        src_v: &src_v_strided,
        src_y_frame: &src_y_strided,
        base_y: 0,
        base_uv: 0,
        rows_y: &rows_y,
        rows_u: &rows_u,
        rows_v: &rows_v,
        rdmult,
        ssim: None,
        sharpness,
        enable_optimize_b: TrellisOptType::NoEstimateYrdTrellisOpt,
        qm_levels: None,
        tune: Default::default(),
        deltaq: objective_deltaq.as_ref().map(|model| DeltaQFrameCtx {
            quants: &quants,
            deq: &deq,
            base_qindex: qindex,
            delta_q_res,
            deltaq_strength: 0,
            perceptual_ai: None,
            perceptual_wavelet: None,
            objective: Some(model),
            objective_sb_rdmult: None,
            sb_mi,
            delta_lf_present: false,
            nonrd: false,
            custom_sb_qindex: None,
        }),
        use_chroma_trellis_rd_mult: false,
        coeff_costs_y: &frame_real.coeff_costs_y,
        coeff_costs_uv: &frame_real.coeff_costs_uv,
        txfm_partition_costs: [[0i32; 2]; 21],
        tx_type_costs: &frame_real.tx_type_costs_y,
    };
    // GOOD's resolution-dependent partition_search_breakout_{dist,rate}_thr.
    let partition_breakout = match (cpu_used, w.min(h) >= 720) {
        (2, false) => (1 << 22, 100),
        (2, true) => (1 << 24, 120),
        (3, false) => (1 << 23, 120),
        (3, true) => (1 << 25, 200),
        _ => (0, 0),
    };
    let motion_models = references.map(|reference| {
        reference
            .filter(|_| cpu_used > 0 && sb_px == 128)
            .map(|reference| {
                crate::inter_partition::InterPartitionModel::new(
                    reference,
                    cpu_used,
                    header.allow_high_precision_mv,
                )
            })
    });
    let inter_rd_models = (cpu_used > 0 && sharpness == 0).then(std::sync::Mutex::default);
    let pick_cfg = PickFrameCfg {
        fixed_partition_size: None,
        fs_sf: Default::default(),
        inter: Some(crate::partition_pick::InterSearchCfg {
            costs: &frame_inter_costs,
            interp_costs: &interp_costs,
            // `use_more_sharp_interp = boosted ? 0 : 1` (GOOD base,
            // speed_features.c:1139): the low-delay P (LF_UPDATE) is
            // never boosted.
            use_more_sharp_interp: !boosted,
            low_complexity_decode,
            cpu_used,
            update_type,
            tx_type_probs,
            inter_rd_models: inter_rd_models.as_ref(),
            tpl: lookahead
                .filter(|_| {
                    !matches!(
                        update_type,
                        FrameUpdateType::Overlay | FrameUpdateType::IntnlOverlay
                    )
                })
                .map(|(tpl, index, _)| (tpl, index)),
            partition_breakout,
            max_partition_model: motion_models[if update_type == FrameUpdateType::Overlay {
                6
            } else {
                0
            }]
            .as_ref(),
            motion_models: &motion_models,
            mv_costs: None,
            // dequant_QTX[1] — identical across planes (zero delta-q).
            dequant_ac: i32::from(rows_y.dequant[1]),
            allow_high_precision_mv: header.allow_high_precision_mv,
            is_integer_mv: header.cur_frame_force_integer_mv,
            sign_bias: frame_motion.map_or([0; 8], |m| m.side.map(|side| i8::from(side > 0))),
            order_offsets: frame_motion.map_or([0; 8], |m| m.order_offsets),
            reference_pruning: frame_motion
                .map_or_else(ReferencePruning::default, |m| m.reference_pruning),
            show_frame: header.prefix.show_frame,
            allow_ref_frame_mvs: header.allow_ref_frame_mvs,
            temporal_mvs: frame_motion.and_then(|m| m.temporal),
            skip_mode_refs,
            switchable_motion_mode: header.switchable_motion_mode,
            allow_warped_motion: header.allow_warped_motion,
            search_warped_motion: header.allow_warped_motion && sharpness != 3,
            search_obmc: enable_obmc && sharpness != 3,
            winner_motion_modes: cpu_used >= 3 && !boosted,
            global_motion,
            enable_global_motion,
        }),
        intra_tools: Default::default(),
        mode_costs: &frame_real.mode_costs,
        tx_size_costs: &frame_real.tx_size_costs,
        skip_costs: &frame_real.skip_costs,
        tx_type_costs_y: &frame_real.tx_type_costs_y,
        pol: &pol,
        uv_lp: &uv_lp,
        intra_uv_mode_cost: &frame_real.mode_costs.intra_uv_mode_cost,
        cfl_costs: &frame_real.cfl_costs,
        partition_costs: &frame_real.partition_costs,
        partition_cdfs: &frame_real.partition_cdf,
        allintra: false,
        speed: 0,
        qindex,
        enable_filter_intra,
        enable_tx64: true,
        enable_rect_tx: true,
        intra_pruning_with_hog: true,
        enable_rect_partitions: true,
        less_rectangular_check_level: if cpu_used == 3 && qindex < 170 { 2 } else { 1 },
        max_partition_size: sb_block,
        min_partition_size: 0,
        enable_1to4_partitions: true,
        enable_ab_partitions: true,
        allow_screen_content_tools: header.allow_screen_content_tools,
        qm_levels: None,
        palette_costs: (header.allow_screen_content_tools && enable_palette)
            .then_some(&frame_real.palette_costs),
        intrabc: None,
        search_allow_intrabc: false,
    };
    let pack_cfg = crate::pack::PackCfg {
        enable_filter_intra,
        tx_mode_is_select: cpu_used > 0 && !header.coded_lossless,
        signal_gate: qindex > 0,
        allow_update_cdf: !header.prefix.disable_cdf_update,
        base_qindex: qindex,
        delta_q_present,
        delta_q_res: if delta_q_present { delta_q_res } else { 0 },
        allow_screen_content_tools: header.allow_screen_content_tools,
        allow_intrabc: false,
        search_allow_intrabc: false,
        // KB-42: `select_tx_mode` (rdopt_utils.h:390-400) reads the SEARCH-time
        // `tx_size_search_method`, so a header that ends TX_MODE_LARGEST via the
        // `txb_split_count == 0` flip (encodeframe.c:2797) still searched SELECT.
        search_tx_mode_is_select: !header.coded_lossless,
    };

    let mut recon_y = src_y_strided.clone();
    let mut recon_u = src_u_strided.clone();
    let mut recon_v = src_v_strided.clone();
    let mut enc = OdEcEnc::new();
    let mut stored_motion = Vec::new();
    let mut trees = pack_tile_lr_pulse(
        &mut enc,
        &env,
        &pick_cfg,
        &pack_cfg,
        &mut kf_write,
        &mut recon_y,
        &mut recon_u,
        &mut recon_v,
        0,
        0,
        n_sb_y,
        n_sb_x,
        sb_mi,
        sb_block,
        None,
        Some(&mut inter_cdfs),
        stop,
        frame_motion.map(|m| (m.side, &mut stored_motion)),
    )?;
    let tx_type_counts = inter_cdfs.tx_type_counts.take();
    assert_eq!(
        trees.len(),
        (n_sb_x * n_sb_y) as usize,
        "P pack_tile must walk every SB"
    );
    let motion_stats = (keep_reference
        && crate::mv_precision::uses_previous_motion(cpu_used, update_type))
    .then(|| {
        let cdfs = primary.map_or_else(Default::default, PFrameContext::motion_cdfs);
        crate::mv_precision::MotionStats::collect(
            &env,
            &trees,
            cdfs,
            (header.prefix.order_hint, qindex),
            header.allow_high_precision_mv,
        )
    });
    header.tx_mode_select = pack_cfg.search_tx_mode_is_select
        && crate::key_frame::txb_split_count(&trees, mi_rows, mi_cols, n_sb_x, sb_mi, sb_block) > 0;
    header.skip_mode_flag = trees
        .iter()
        .any(|tree| tree.any_leaf(|winner| winner.skip_mode_second_mv.is_some()));
    header.reference_mode_select = header.skip_mode_flag
        || trees
            .iter()
            .any(|tree| tree.any_leaf(|winner| winner.motion_mode.compound.is_some()));
    header.skip_mode_allowed &= header.reference_mode_select;
    // fix_interp_filter: the non-dual search picks one filter per block.
    // A fixed frame filter is signaled if every inter winner used the same
    // filter, including the blocks with no per-block interpolation symbol.
    let filters = trees
        .iter()
        .fold(0, |used, tree| used | interp_filters(tree));
    header.interp_filter = if filters.is_power_of_two() {
        filters.trailing_zeros() as i32
    } else {
        SWITCHABLE_INTERP_FILTER
    };
    let mi = build_lf_mi_grid(&trees, mi_rows, mi_cols, n_sb_x, sb_mi, sb_block);
    let lf_frame = LfSearchFrame {
        recon_y: &recon_y,
        recon_u: &recon_u,
        recon_v: &recon_v,
        src_y: &src_y_strided,
        src_u: &src_u_strided,
        src_v: &src_v_strided,
        stride,
        crop_width: w as u32,
        crop_height: h as u32,
        ss_x,
        ss_y,
        bd: i32::from(bd),
        monochrome: mono,
        mi: &mi,
        mi_rows,
        mi_cols,
        delta_lf_present: false,
    };
    // GOOD speed 3 stops inter-frame LPF search before the last two refinements.
    let coarse_lf_search = cpu_used >= 3;
    let (loopfilter_seed, filtered_sse) = if bd == 8 {
        let lowbd = lf_frame.stage_lowbd();
        pick_inter_filter_level(
            &lf_frame.as_lowbd(&lowbd),
            previous_lf,
            coarse_lf_search,
            stop,
        )
    } else {
        pick_inter_filter_level(&lf_frame, previous_lf, coarse_lf_search, stop)
    }?;
    header.loopfilter = loopfilter_seed;
    if let Some(mode) = low_complexity_decode {
        if let Some(context) = lf_context {
            let unfiltered_sse = mode
                .hd
                .filter(|sf| sf.skip_loop_filter_using_error)
                .map(|_| lf_frame.unfiltered_sse());
            let errors = unfiltered_sse.as_ref().map(|sse| {
                (
                    &sse[..header.num_planes],
                    &filtered_sse[..header.num_planes],
                )
            });
            if skip_inter_luma_filter(
                &loopfilter_seed,
                context,
                mode.adaptive_luma_filter_skip,
                errors,
            ) {
                header.loopfilter.filter_level = [0, 0];
            }
        }
    }
    if let Some(stop) = stop {
        stop.check()?;
    }
    let (cdef, lr, post_cdef) =
        if keep_reference || header.cdef.enable_cdef || header.restoration.enable_restoration {
            pick_lowdelay_p_postfilters(
                header,
                &env,
                &mi,
                [&mut recon_y, &mut recon_u, &mut recon_v],
                cpu_used,
                low_complexity_decode.and_then(|mode| mode.hd),
                lf_context.map_or(1, |context| context.pyramid_level),
                (n_sb_x, n_sb_y),
                keep_reference,
                &kf_init(),
                boosted,
            )
        } else {
            (None, None, None)
        };
    let lr = lr.filter(|r| r.frame_restoration_type.iter().any(|&t| t != RESTORE_NONE));
    let reference = if keep_reference {
        Some(RefFrame::from_reconstruction(
            header,
            [&recon_y, &recon_u, &recon_v],
            post_cdef,
            lr.as_ref(),
            stride,
            dims,
            (ss_x, ss_y),
            bd,
            stop,
        )?)
    } else {
        None
    };
    let write_interp_symbols = header.interp_filter == SWITCHABLE_INTERP_FILTER;
    if cdef.is_none()
        && lr.is_none()
        && search_interp_symbols == write_interp_symbols
        && inter_cdfs.signal_skip_mode == header.skip_mode_flag
        && inter_cdfs.signal_reference_mode == header.reference_mode_select
        && pack_cfg.tx_mode_is_select == header.tx_mode_select
    {
        if !header.reference_mode_select {
            inter_cdfs.comp_inter = inter_init().comp_inter;
        }
        let context = keep_reference.then(|| {
            if header.refresh_frame_context_disabled {
                PFrameContext::saved(kf_init(), inter_init())
            } else {
                PFrameContext::saved(kf_write, inter_cdfs)
            }
        });
        return Ok(PackedLowDelayP {
            tile: enc.done().to_vec(),
            reference,
            context,
            loopfilter_seed,
            stored_motion,
            tx_type_counts,
            motion_stats,
        });
    }
    let lr_pack = lr.as_ref().map(|lr| LrPackParams {
        cfg: LrFrameConfig {
            frame_restoration_type: lr.frame_restoration_type,
            unit_size: [lr.unit_size; 3],
            crop_width: w as i32,
            crop_height: h as i32,
            superres_denom: 0,
        },
        units: [&lr.units[0], &lr.units[1], &lr.units[2]],
        num_planes: header.num_planes,
    });
    recon_y.copy_from_slice(&src_y_strided);
    recon_u.copy_from_slice(&src_u_strided);
    recon_v.copy_from_slice(&src_v_strided);
    let mut enc = OdEcEnc::new();
    enc.allow_update_cdf = pack_cfg.allow_update_cdf;
    let pack_cfg = crate::pack::PackCfg {
        tx_mode_is_select: header.tx_mode_select,
        ..pack_cfg
    };
    let mut kf_final = kf_init();
    let mut inter_final = inter_init().with_interp_symbols(write_interp_symbols);
    inter_final.switchable_motion_mode = header.switchable_motion_mode;
    inter_final.signal_reference_mode = header.reference_mode_select;
    inter_final.signal_skip_mode = header.skip_mode_flag;
    if header.reference_mode_select {
        inter_final = inter_final.search_reference_modes();
    } else {
        inter_final.comp_inter = None;
    }
    pack_tile_from_trees_lr_pulse(
        &mut enc,
        &env,
        &pick_cfg,
        &pack_cfg,
        &mut kf_final,
        &mut recon_y,
        &mut recon_u,
        &mut recon_v,
        &mut trees,
        0,
        0,
        n_sb_y,
        n_sb_x,
        sb_mi,
        sb_block,
        cdef,
        lr_pack.as_ref(),
        Some(&mut inter_final),
        stop,
    )?;
    let context = keep_reference.then(|| {
        if header.refresh_frame_context_disabled {
            PFrameContext::saved(kf_init(), inter_init())
        } else {
            // The search may update compound-reference costs while the
            // emitted frame uses single-reference syntax. Save the decoder's
            // unchanged compound CDF for frames that use this context.
            if !header.reference_mode_select {
                inter_final.comp_inter = inter_init().comp_inter;
            }
            PFrameContext::saved(kf_final, inter_final)
        }
    });
    Ok(PackedLowDelayP {
        tile: enc.done().to_vec(),
        reference,
        context,
        loopfilter_seed,
        stored_motion,
        tx_type_counts,
        motion_stats,
    })
}

fn interp_filters(tree: &crate::encode_sb::SbTree) -> u8 {
    use crate::encode_sb::{LeafWinner, SbTree};

    let filter = |w: &LeafWinner| {
        if w.is_inter && !w.motion_mode.skip_interp_filter {
            1 << w.interp_filter
        } else {
            0
        }
    };
    match tree {
        SbTree::Absent => 0,
        SbTree::Leaf(w) => filter(w),
        SbTree::Split(children) => children.iter().map(interp_filters).fold(0, |a, b| a | b),
        SbTree::Horz(leaves) | SbTree::Vert(leaves) => {
            leaves.iter().map(filter).fold(0, |a, b| a | b)
        }
        SbTree::HorzA(leaves)
        | SbTree::HorzB(leaves)
        | SbTree::VertA(leaves)
        | SbTree::VertB(leaves) => leaves.iter().map(filter).fold(0, |a, b| a | b),
        SbTree::Horz4(leaves) | SbTree::Vert4(leaves) => {
            leaves.iter().flatten().map(filter).fold(0, |a, b| a | b)
        }
    }
}

fn pick_lowdelay_p_postfilters(
    header: &mut FrameHeaderObu,
    env: &crate::encode_sb::SbEncodeEnv<'_>,
    mi: &[aom_dsp::loopfilter::frame::LfMi],
    [y, u, v]: [&mut [u16]; 3],
    speed: i32,
    decode: Option<crate::low_complexity_decode::HdOverrides>,
    pyramid_level: u8,
    (n_sb_x, n_sb_y): (i32, i32),
    keep_reference: bool,
    fc: &KfFrameContext,
    boosted: bool,
) -> (
    Option<crate::pack::CdefPackState>,
    Option<aom_dsp::restore::pick::LrSearchOutcome>,
    Option<[Vec<u16>; 3]>,
) {
    use crate::pickcdef::{CdefSearchFrame, av1_cdef_search_with_decode_adaptation};
    use crate::speed_features::{
        CDEF_FAST_SEARCH_LVL1, CDEF_FAST_SEARCH_LVL2, CDEF_FULL_SEARCH, lr_search_sf_good,
    };
    use aom_dsp::cdef::frame::{CdefFrameParams, cdef_frame};
    use aom_dsp::loopfilter::frame::{LfFrameBuf, LfMiGrid, LfParams, loop_filter_frame_opt};
    use aom_dsp::quant::av1_dc_quant_qtx;
    use aom_dsp::restore::pick::{LrPlanePixels, LrSearchInput, pick_filter_restoration};
    use aom_dsp::txb::cost_tokens_from_cdf;

    let w = env.frame_width;
    let h = env.frame_height;
    let bd = env.bd;
    let lf = &header.loopfilter;
    if lf.filter_level != [0, 0] {
        loop_filter_frame_opt(
            &mut LfFrameBuf {
                y,
                u,
                v,
                y_stride: env.stride,
                uv_stride: env.stride,
                crop_width: w as u32,
                crop_height: h as u32,
                ss_x: env.ss_x,
                ss_y: env.ss_y,
                bd: i32::from(bd),
            },
            &LfMiGrid {
                mi,
                stride: env.mi_cols as usize,
                mi_rows: env.mi_rows,
                mi_cols: env.mi_cols,
            },
            &LfParams {
                filter_level: lf.filter_level,
                filter_level_u: lf.filter_level_u,
                filter_level_v: lf.filter_level_v,
                sharpness: lf.sharpness_level,
                mode_ref_delta_enabled: lf.mode_ref_delta_enabled,
                ref_deltas: lf.ref_deltas,
                mode_deltas: lf.mode_deltas,
                ..Default::default()
            },
            0,
            header.num_planes,
        );
    }

    let qindex = header.quant.base_qindex;
    let mut filtered = None;
    let cdef_pack = if header.cdef.enable_cdef {
        let method = if speed >= 3 && w.min(h) < 720 {
            CDEF_FAST_SEARCH_LVL2
        } else if speed >= 1 {
            CDEF_FAST_SEARCH_LVL1
        } else {
            CDEF_FULL_SEARCH
        };
        let cdef = av1_cdef_search_with_decode_adaptation(
            &CdefSearchFrame {
                recon_y: y,
                recon_u: u,
                recon_v: v,
                src_y: env.src_y,
                src_u: env.src_u,
                src_v: env.src_v,
                stride: env.stride,
                mi,
                mi_rows: env.mi_rows,
                mi_cols: env.mi_cols,
                ss_x: env.ss_x,
                ss_y: env.ss_y,
                monochrome: env.monochrome,
                bd,
                base_qindex: qindex,
                rdmult: env.rdmult,
            },
            method,
            None,
            decode
                .filter(|sf| sf.adaptive_cdef_mode > 0)
                .map(|_| pyramid_level),
        );
        header.cdef.cdef_bits = cdef.cdef_bits;
        header.cdef.cdef_damping = cdef.cdef_damping;
        header.cdef.nb_cdef_strengths = cdef.nb_cdef_strengths;
        header.cdef.cdef_strengths = cdef.cdef_strengths;
        header.cdef.cdef_uv_strengths = cdef.cdef_uv_strengths;
        if (header.restoration.enable_restoration || keep_reference)
            && (cdef.cdef_bits != 0
                || cdef.cdef_strengths.iter().any(|&s| s != 0)
                || cdef.cdef_uv_strengths.iter().any(|&s| s != 0))
        {
            // Restoration reads the deblocked stripe boundaries and the
            // post-CDEF reconstruction as distinct inputs.
            let [mut cy, mut cu, mut cv] = [y.to_vec(), u.to_vec(), v.to_vec()];
            let skip: Vec<bool> = mi.iter().map(|m| m.skip_txfm).collect();
            cdef_frame(
                &mut cy,
                env.stride,
                &mut cu,
                &mut cv,
                env.stride,
                &CdefFrameParams {
                    mi_rows: env.mi_rows,
                    mi_cols: env.mi_cols,
                    num_planes: header.num_planes,
                    ss_x: env.ss_x,
                    ss_y: env.ss_y,
                    bit_depth: i32::from(bd),
                    damping: cdef.cdef_damping,
                    cdef_strengths: cdef.cdef_strengths,
                    cdef_uv_strengths: cdef.cdef_uv_strengths,
                    skip_txfm: &skip,
                    unit_strength: &cdef.unit_strength,
                },
            );
            filtered = Some([cy, cu, cv]);
        }
        (cdef.cdef_bits > 0).then_some(crate::pack::CdefPackState {
            cdef_bits: cdef.cdef_bits as u32,
            unit_strength: cdef.unit_strength,
            nhfb: cdef.nhfb,
        })
    } else {
        None
    };

    if !header.restoration.enable_restoration {
        return (cdef_pack, None, filtered);
    }
    let mut wiener_cost = [0; 2];
    let mut sgrproj_cost = [0; 2];
    let mut switchable_cost = [0; 3];
    cost_tokens_from_cdf(&mut wiener_cost, &fc.wiener_restore, None);
    cost_tokens_from_cdf(&mut sgrproj_cost, &fc.sgrproj_restore, None);
    cost_tokens_from_cdf(&mut switchable_cost, &fc.switchable_restore, None);
    let mut sf = lr_search_sf_good(speed, qindex, w as usize, h as usize, boosted);
    sf.disable_loop_restoration_chroma = !boosted && speed >= 2;
    if let Some(decode) = decode {
        decode.apply_restoration(&mut sf);
    }
    let lr = pick_filter_restoration(&LrSearchInput {
        planes: [env.src_y, env.src_u, env.src_v]
            .into_iter()
            .zip([&*y, &*u, &*v])
            .take(header.num_planes)
            .enumerate()
            .map(|(plane, (src, deblocked))| LrPlanePixels {
                src,
                deblocked,
                cur: filtered.as_ref().map_or(deblocked, |cur| &cur[plane]),
                stride: env.stride,
            })
            .collect(),
        crop_width: w,
        crop_height: h,
        ss_x: env.ss_x,
        ss_y: env.ss_y,
        bit_depth: i32::from(bd),
        highbd: bd > 8,
        rdmult: i64::from(env.rdmult),
        dc_quant_qtx: i32::from(av1_dc_quant_qtx(qindex, 0, bd)),
        mib_size_log2: header.tile_info.mib_size_log2 as i32,
        mi_rows: env.mi_rows,
        mi_cols: env.mi_cols,
        tile_sb_rows: vec![(0, n_sb_y)],
        tile_sb_cols: vec![(0, n_sb_x)],
        wiener_restore_cost: wiener_cost,
        sgrproj_restore_cost: sgrproj_cost,
        switchable_restore_cost: switchable_cost,
        threads: 1,
        sf,
    });
    header.restoration.frame_restoration_type = lr.frame_restoration_type;
    header.restoration.restoration_unit_size = [lr.unit_size; 3];
    (cdef_pack, Some(lr), filtered)
}
