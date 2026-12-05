//! One-pass GOOD video encoding with displayed references and zero lookahead.

use std::{num::NonZeroU32, sync::Arc};

use aom_dsp::entropy::dv_ref::TplField;
use aom_dsp::entropy::header::{FrameHeaderObu, LoopfilterHeader};
use aom_dsp::entropy::motion_field::{MotionFieldReference, MvRefCell, setup_motion_field};
use aom_dsp::entropy::partition::get_relative_dist;
use whereat::{At, at};

use crate::inter_frame::{
    FrameMotionInput, InterFrameInput, InterFrameSettings, LowDelayPHeaderParams, PFrameContext,
    RefFrame, ReferencePruning, derive_lowdelay_p_frame_header, pack_lowdelay_p_with_context,
};
use crate::key_frame::{
    CodingTools, EncodeConfig, EncodeEstimate, KeyFrameConfig, KeyFrameError, KeyFrameMode,
    KeyFramePlanes, QualityTools, encode_lowdelay_good_key_frame_impl, temporal_delimiter_obu,
    validate_planes,
};
use crate::low_complexity_decode::LowComplexityDecode;
use crate::obu_assemble::assemble_obu_frame_single_tile;
use crate::rc::base_qindex_lowdelay_p_from_cq;
use crate::rd::EncMode;
use crate::ref_gop::{
    FrameType, FrameUpdateType, LAST_SLOT, PRIMARY_REF_NONE, RefFrameMapPair, RefbufState,
    choose_primary_ref_frame, get_ref_frames, get_refresh_frame_flags, refresh_ref_frame_map,
};

mod lookahead;
pub use lookahead::LookaheadGoodEncoder;

const REFERENCE_SLOTS: usize = 8;
const KEY_PYRAMID_LEVEL: u8 = 1;
const REFERENCE_PRIORITY: [usize; 7] = [LAST_SLOT, 6, 4, 3, 5, 1, 2];

/// `enforce_max_ref_frames` for GOOD speeds through 3.
fn limit_good_references<T>(references: &mut [Option<T>; 7], speed: i32, last2_distance: u32) {
    if speed < 2 {
        return;
    }
    let max_refs = if speed >= 3 && references[1].is_some() && last2_distance > 2 {
        5
    } else {
        6
    };
    let mut active = references.iter().flatten().count();
    for reference in [2, 1] {
        if active <= max_refs {
            break;
        }
        active -= usize::from(references[reference].take().is_some());
    }
}

fn reference_pruning(
    (speed, update): (i32, crate::rd::FrameUpdateType),
    short_side: usize,
    offsets: [i32; 8],
    active: &crate::inter_frame::PredictionReferences<'_>,
    qindex: [i32; 7],
) -> ReferencePruning {
    use crate::rd::FrameUpdateType::{Arf, Gf};
    let mut nearest = 0;
    for direction in [-1, 1] {
        if let Some(reference) = (1..8)
            .filter(|&r| active[r - 1].is_some() && offsets[r].signum() == direction)
            .min_by_key(|&r| offsets[r].abs())
        {
            nearest |= 1 << reference;
        }
    }
    let keep = match speed {
        0 | 1 => {
            return ReferencePruning {
                nearest,
                ..ReferencePruning::default()
            };
        }
        2 if matches!(update, Arf | Gf) => 5,
        _ => 3,
    };
    let mut ranks = [0, 1, 2, 3, 4, 5, 6];
    ranks.sort_by_key(|&r| {
        let score = if active[r].is_some() {
            offsets[r + 1].abs() + qindex[r]
        } else {
            i32::MAX
        };
        (score, r)
    });
    let top_mask = |n| ranks[..n].iter().fold(0, |mask, r| mask | (1 << (r + 1)));
    ReferencePruning {
        single: top_mask(keep) | nearest,
        compound: if speed >= 3 && short_side > 480 {
            top_mask(3)
        } else {
            u8::MAX
        },
        nearest,
    }
}

#[derive(Clone, Copy)]
struct FramePlan {
    display_order: i32,
    update: FrameUpdateType,
    layer_depth: u8,
    pyramid_level: u8,
    showable: bool,
    boost_index: Option<i32>,
    arnr_enabled: bool,
}

impl FramePlan {
    fn hidden(self) -> bool {
        matches!(
            self.update,
            FrameUpdateType::Arf | FrameUpdateType::IntnlArf
        )
    }

    fn rd_update(self) -> crate::rd::FrameUpdateType {
        use crate::rd::FrameUpdateType as RdUpdate;
        match self.update {
            FrameUpdateType::Kf => RdUpdate::Kf,
            FrameUpdateType::Lf => RdUpdate::Lf,
            FrameUpdateType::Gf => RdUpdate::Gf,
            FrameUpdateType::Arf => RdUpdate::Arf,
            FrameUpdateType::Overlay => RdUpdate::Overlay,
            FrameUpdateType::IntnlOverlay => RdUpdate::IntnlOverlay,
            FrameUpdateType::IntnlArf => RdUpdate::IntnlArf,
        }
    }
}

struct ReferencePicture {
    map: RefFrameMapPair,
    frame: RefFrame,
    context: Option<PFrameContext>,
    luma_filter_level: [i32; 2],
    ref_order_hints: [i32; 8],
    global_motion: [aom_dsp::entropy::header::WarpedMotionParams; 7],
    motion: Vec<MvRefCell>,
    base_qindex: i32,
}

/// A native, single-tile GOOD encoder for constant-quality low-delay video.
///
/// Encodes a shown key frame followed by shown P frames. Accepts packed input
/// planes with one fixed geometry and format. Each call returns one AV1
/// temporal unit, ready to append to an AV1 low-overhead OBU stream or mux.
/// Inter search supports single-reference and regular compound prediction.
pub struct LowDelayGoodEncoder {
    cfg: KeyFrameConfig,
    fps: f64,
    fast_decode: Option<LowComplexityDecode>,
    enable_reference_mvs: bool,
    enable_warped_motion: bool,
    enable_obmc: bool,
    enable_global_motion: bool,
    frame_limit: Option<i32>,
    max_gf_interval: i32,
    key_header: Option<FrameHeaderObu>,
    previous_screen_source: Option<Arc<[u16]>>,
    map: [Option<Arc<ReferencePicture>>; REFERENCE_SLOTS],
    previous_lf: LoopfilterHeader,
    context_slots: [i32; REFERENCE_SLOTS],
    next_display_order: i32,
    avg_inter_qindex: i32,
    last_motion_cdfs: crate::inter_costs::MotionVectorCdfs,
    motion_stats: Option<crate::mv_precision::MotionStats>,
    tx_type_probs: crate::tx_type_probs::FrameTxProbs,
}

impl LowDelayGoodEncoder {
    fn snapshot(&self) -> Self {
        Self {
            key_header: self.key_header.clone(),
            previous_screen_source: self.previous_screen_source.clone(),
            map: self.map.clone(),
            ..*self
        }
    }

    /// Start a low-delay stream using GOOD speed 0–3 and the supplied fixed
    /// frame parameters. `low_complexity_decode` requests libaom's decoder
    /// complexity tuning at eligible speeds, dimensions, and sharpness.
    /// Pass a frame limit when known so the final GOP uses its exact length.
    pub fn new(
        mut cfg: KeyFrameConfig,
        fps: f64,
        low_complexity_decode: bool,
        frame_limit: Option<NonZeroU32>,
    ) -> Result<Self, At<KeyFrameError>> {
        cfg.usage = 0;
        cfg.validate_frame_parameters().map_err(|err| at!(err))?;
        if !(0..=3).contains(&cfg.cpu_used) {
            return Err(at!(KeyFrameError::Unsupported(
                "GOOD video speed must be 0 through 3"
            )));
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err(at!(KeyFrameError::Unsupported(
                "video fps must be positive and finite"
            )));
        }
        let tiles = cfg.derive_tiles().map_err(|err| at!(err))?;
        if tiles.rows != 1 || tiles.cols != 1 {
            return Err(at!(KeyFrameError::Unsupported(
                "GOOD video requires a single tile"
            )));
        }
        if cfg.cq_level == 0 || cfg.film_grain.is_some() || cfg.superres_denom != 0 {
            return Err(at!(KeyFrameError::Unsupported(
                "low-delay video requires a lossy stream with no superres or film grain"
            )));
        }
        let quality = QualityTools {
            sharpness: cfg.quality.sharpness,
            ..Default::default()
        };
        if cfg.quality != quality || cfg.mode != KeyFrameMode::LibaomExact {
            return Err(at!(KeyFrameError::Unsupported(
                "low-delay video requires default PSNR tuning"
            )));
        }
        let tools = CodingTools {
            enable_intra_edge_filter: cfg.tools.enable_intra_edge_filter,
            enable_filter_intra: cfg.tools.enable_filter_intra,
            reduced_tx_type_set: cfg.tools.reduced_tx_type_set,
            cdf_update_mode: cfg.tools.cdf_update_mode,
            ..Default::default()
        };
        if cfg.tools != tools {
            return Err(at!(KeyFrameError::Unsupported(
                "low-delay video coding tools"
            )));
        }
        let fast_decode = LowComplexityDecode::for_encoder(
            low_complexity_decode,
            EncMode::Good,
            cfg.cpu_used,
            cfg.width,
            cfg.height,
            cfg.quality.sharpness as u8,
        );
        let frame_limit = frame_limit
            .map(|limit| i32::try_from(limit.get()))
            .transpose()
            .map_err(|_| at!(KeyFrameError::Unsupported("video frame limit")))?;
        let min_gf = crate::rate_model::rc_get_default_min_gf_interval(
            cfg.width as i32,
            cfg.height as i32,
            fps,
        );
        let max_gf_interval = crate::ratectrl::default_max_gf_interval(fps, min_gf);
        Ok(Self {
            cfg,
            fps,
            fast_decode,
            enable_reference_mvs: false,
            enable_warped_motion: false,
            enable_obmc: false,
            enable_global_motion: false,
            frame_limit,
            max_gf_interval,
            key_header: None,
            previous_screen_source: None,
            map: Default::default(),
            previous_lf: Default::default(),
            context_slots: [-1; REFERENCE_SLOTS],
            next_display_order: 0,
            avg_inter_qindex: 127,
            last_motion_cdfs: Default::default(),
            motion_stats: None,
            tx_type_probs: Default::default(),
        })
    }

    /// Enable or disable temporal motion-vector prediction before encoding
    /// the first frame. Starts disabled. Fast-decode can disable its use per
    /// frame while keeping the sequence-level capability.
    pub fn set_reference_frame_mvs(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        if self.key_header.is_some() {
            return Err(at!(KeyFrameError::Unsupported(
                "sequence tools are fixed after the first frame"
            )));
        }
        self.enable_reference_mvs = enabled;
        Ok(())
    }

    /// Enable or disable local warped prediction before encoding the first
    /// frame. Starts disabled.
    pub fn set_warped_motion(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        if self.key_header.is_some() {
            return Err(at!(KeyFrameError::Unsupported(
                "sequence tools are fixed after the first frame"
            )));
        }
        self.enable_warped_motion = enabled;
        Ok(())
    }

    /// Enable or disable overlapped block motion compensation before encoding
    /// the first frame. Starts disabled.
    pub fn set_obmc(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        if self.key_header.is_some() {
            return Err(at!(KeyFrameError::Unsupported(
                "frame tools are fixed after the first frame"
            )));
        }
        self.enable_obmc = enabled;
        Ok(())
    }

    /// Enable or disable frame-level global motion before encoding the first
    /// frame. Starts disabled.
    pub fn set_global_motion(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        if self.key_header.is_some() {
            return Err(at!(KeyFrameError::Unsupported(
                "frame tools are fixed after the first frame"
            )));
        }
        self.enable_global_motion = enabled;
        Ok(())
    }

    /// Estimate peak memory above the caller's own source planes and output.
    /// Includes the live reference pictures and their entropy contexts.
    pub fn estimate(&self) -> EncodeEstimate {
        let (w, h) = (self.cfg.width as u64, self.cfg.height as u64);
        let (cw, ch) = self.cfg.chroma_dims();
        let reference_bytes = 2 * (w * h + 2 * (cw as u64) * (ch as u64));
        let motion_bytes = if self.cfg.cpu_used > 0 && self.cfg.sb_size_128 {
            7 * crate::inter_partition::InterPartitionModel::allocation_bytes(w, h)
        } else {
            0
        };
        let global_motion_bytes = if self.enable_global_motion {
            // Two luma pyramids, FAST-9 scores and coordinates, and flow buffers.
            24 * w * h + (1 << 20)
        } else {
            0
        };
        EncodeEstimate {
            peak_memory_bytes: self.cfg.estimate().peak_memory_bytes
                + (REFERENCE_SLOTS as u64) * (reference_bytes + (1 << 20))
                + 2 * w * h
                + motion_bytes
                + global_motion_bytes,
        }
    }

    /// Encode one displayed frame. An error leaves the stream state unchanged.
    pub fn encode(
        &mut self,
        planes: KeyFramePlanes<'_>,
        opts: &EncodeConfig<'_>,
    ) -> Result<Vec<u8>, At<KeyFrameError>> {
        self.encode_planned(planes, opts, None, None, None)
    }

    fn encode_planned(
        &mut self,
        planes: KeyFramePlanes<'_>,
        opts: &EncodeConfig<'_>,
        tpl: Option<(&crate::tpl_model::TplParams, i32)>,
        unfiltered_luma: Option<&[u16]>,
        plan: Option<FramePlan>,
    ) -> Result<Vec<u8>, At<KeyFrameError>> {
        if self
            .frame_limit
            .is_some_and(|limit| self.next_display_order >= limit)
        {
            return Err(at!(KeyFrameError::Unsupported("video frame limit reached")));
        }
        self.cfg
            .check_limits(&opts.limits)
            .map_err(|err| at!(err))?;
        let actual = self.estimate().peak_memory_bytes;
        if let Some(max) = opts.limits.max_memory_bytes {
            if actual > max {
                return Err(at!(KeyFrameError::LimitExceeded {
                    what: "memory_bytes",
                    actual,
                    max
                }));
            }
        }
        if let Some(stop) = opts.stop {
            stop.check()
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
        }
        let cfg = &self.cfg;
        let planned_q =
            tpl.filter(|(tpl, index)| tpl.tpl_stats_ready(*index))
                .map(|(tpl, index)| {
                    tpl.tpl_get_q_index(
                        index,
                        base_qindex_lowdelay_p_from_cq(cfg.cq_level),
                        cfg.bit_depth,
                    )
                });
        if self.key_header.is_none() {
            let encoded = encode_lowdelay_good_key_frame_impl(
                planes,
                cfg,
                opts,
                self.fps,
                self.fast_decode.is_some(),
                true,
                self.enable_reference_mvs,
                self.enable_warped_motion,
                tpl.zip(planned_q)
                    .map(|((params, index), q)| (params, index, q)),
                unfiltered_luma,
            )
            .map_err(|err| at!(err))?;
            let (header, frame) = encoded.reference.ok_or_else(|| {
                at!(KeyFrameError::InternalInvariant(
                    "missing key reconstruction"
                ))
            })?;
            let picture = Arc::new(ReferencePicture {
                map: RefFrameMapPair {
                    pyr_level: i32::from(KEY_PYRAMID_LEVEL),
                    disp_order: 0,
                },
                frame,
                context: encoded.context,
                luma_filter_level: header.loopfilter.filter_level,
                ref_order_hints: [0; 8],
                global_motion: [crate::global_motion::IDENTITY_HEADER; 7],
                motion: Vec::new(),
                base_qindex: header.quant.base_qindex,
            });
            self.map.fill(Some(picture));
            self.previous_screen_source = header
                .prefix
                .allow_screen_content_tools
                .then(|| Arc::from(unfiltered_luma.unwrap_or(planes.y)));
            self.previous_lf = header.loopfilter;
            self.key_header = Some(header);
            self.motion_stats = None;
            self.context_slots[0] = 0;
            self.next_display_order = 1;
            return Ok(encoded.unit);
        }
        let plan = plan.unwrap_or_else(|| self.low_delay_plan());
        self.encode_inter(planes, opts, tpl, planned_q, plan)
    }

    fn reference_map_pairs(&self) -> [RefFrameMapPair; REFERENCE_SLOTS] {
        std::array::from_fn(|i| {
            let Some(picture) = &self.map[i] else {
                return RefFrameMapPair::EMPTY;
            };
            // init_ref_map_pair treats the copies of a shown key frame as
            // available for refresh, keeping its first occurrence active.
            if self.map[..i]
                .iter()
                .flatten()
                .any(|p| Arc::ptr_eq(picture, p))
            {
                RefFrameMapPair::EMPTY
            } else {
                picture.map
            }
        })
    }

    fn low_delay_plan(&self) -> FramePlan {
        let order = self.next_display_order;
        // set_ld_layer_depth (gop_structure.c).
        let position = order % self.max_gf_interval;
        let start = order - position;
        let length = self.frame_limit.map_or(self.max_gf_interval, |limit| {
            (limit - start).min(self.max_gf_interval)
        });
        let max_depth = i32::BITS - (length - 1).leading_zeros();
        let depth = max_depth.saturating_sub(position.trailing_zeros().min(6)) as u8;
        FramePlan {
            display_order: order,
            update: if position == 0 {
                FrameUpdateType::Gf
            } else {
                FrameUpdateType::Lf
            },
            layer_depth: depth,
            pyramid_level: depth.max(1),
            showable: true,
            boost_index: None,
            arnr_enabled: false,
        }
    }

    fn encode_inter(
        &mut self,
        planes: KeyFramePlanes<'_>,
        opts: &EncodeConfig<'_>,
        tpl: Option<(&crate::tpl_model::TplParams, i32)>,
        planned_q: Option<i32>,
        plan: FramePlan,
    ) -> Result<Vec<u8>, At<KeyFrameError>> {
        let cfg = &self.cfg;
        let key = self
            .key_header
            .as_ref()
            .ok_or_else(|| at!(KeyFrameError::InternalInvariant("missing key header")))?;
        opts.check_alloc_budget(cfg.estimate().peak_memory_bytes)
            .map_err(|err| at!(err))?;
        validate_planes(planes, cfg).map_err(|err| at!(err))?;
        let order = plan.display_order;
        let show = !plan.hidden();
        let next_order = self
            .next_display_order
            .checked_add(i32::from(show))
            .ok_or_else(|| at!(KeyFrameError::Unsupported("video order limit")))?;
        let depth = plan.layer_depth;
        let pyramid_level = plan.pyramid_level;
        let context_type = match depth {
            0 => 0,
            1 => 1,
            6 | 7 => 4,
            _ => 7,
        };
        let update_type = plan.update;
        let rd_update = plan.rd_update();
        let qindex = planned_q.unwrap_or_else(|| {
            if update_type == FrameUpdateType::Gf {
                self.golden_qindex(order)
            } else {
                base_qindex_lowdelay_p_from_cq(cfg.cq_level)
            }
        });
        let pairs = self.reference_map_pairs();
        let refs = get_ref_frames(&pairs, order, None);
        let refs: [i32; 7] = std::array::from_fn(|r| refs[r]);
        let flags = get_refresh_frame_flags(
            &pairs,
            RefbufState::Update,
            FrameType::Inter,
            false,
            update_type,
            &[-1; REFERENCE_SLOTS],
            true,
            order,
            None,
        )
        .ok_or_else(|| {
            at!(KeyFrameError::InternalInvariant(
                "no available reference slot"
            ))
        })?;
        let picture = |r: usize| {
            self.map[refs[r] as usize]
                .as_deref()
                .ok_or_else(|| at!(KeyFrameError::InternalInvariant("missing mapped reference")))
        };
        let mut prediction_refs = [None; 7];
        // get_ref_frame_flags keeps the highest-priority name for each buffer.
        let mut used = 0u8;
        for index in REFERENCE_PRIORITY {
            let bit = 1 << refs[index];
            if used & bit == 0 {
                prediction_refs[index] = Some(&picture(index)?.frame);
                used |= bit;
            }
        }
        limit_good_references(
            &mut prediction_refs,
            cfg.cpu_used,
            order.abs_diff(pairs[refs[1] as usize].disp_order),
        );
        // GOOD enables alt_ref_search_fp starting at speed 2.
        if update_type == FrameUpdateType::Overlay && (cfg.cpu_used >= 2 || !plan.arnr_enabled) {
            prediction_refs = [None; 7];
            prediction_refs[6] = Some(&picture(6)?.frame);
        }
        let primary_index = choose_primary_ref_frame(
            FrameType::Inter,
            false,
            false,
            &refs,
            self.context_slots[context_type],
        );
        let primary_picture = if primary_index == PRIMARY_REF_NONE {
            None
        } else {
            Some(picture(primary_index as usize)?)
        };
        let primary = primary_picture.and_then(|p| p.context.as_ref());
        let mut header = derive_lowdelay_p_frame_header(
            key,
            &LowDelayPHeaderParams {
                base_qindex: qindex,
                order_hint: order & 127,
                refresh_frame_flags: flags as i32,
                ref_map_idx: refs,
                // GOOD's selective mode updates only intra and hidden frames.
                disable_cdf_update: cfg.tools.cdf_update_mode == 0
                    || (show && cfg.tools.cdf_update_mode != 1),
                reduced_tx_set_used: cfg.tools.reduced_tx_type_set,
                interp_filter: 0,
                loopfilter: key.loopfilter,
                cdef: key.cdef,
            },
        );
        header.prefix.show_frame = show;
        header.prefix.showable_frame = plan.showable;
        header.prefix.primary_ref_frame = primary_index;
        header.prefix.allow_screen_content_tools = key.prefix.allow_screen_content_tools;
        header.allow_screen_content_tools = header.prefix.allow_screen_content_tools;
        // av1_is_integer_mv has an early return for identical co-located
        // blocks. Its other success thresholds cannot be reached since
        // matching and smooth blocks are disjoint subsets of all blocks.
        let integer_mv = show && self.previous_screen_source.as_deref() == Some(planes.y);
        header.prefix.cur_frame_force_integer_mv = integer_mv;
        header.cur_frame_force_integer_mv = integer_mv;
        if crate::mv_precision::uses_previous_motion(cfg.cpu_used, rd_update)
            && let Some(stats) = self.motion_stats
        {
            header.allow_high_precision_mv =
                stats.use_high_precision(header.prefix.order_hint, qindex, (cfg.width, cfg.height));
        }
        header.allow_high_precision_mv &= !integer_mv;
        header.might_allow_warped_motion = self.enable_warped_motion;
        header.allow_warped_motion = self.enable_warped_motion && !integer_mv;
        header.switchable_motion_mode = header.allow_warped_motion || self.enable_obmc;
        let mode = self.fast_decode.map(|mode| {
            mode.for_frame(
                cfg.width,
                cfg.height,
                FrameType::Inter,
                rd_update,
                pyramid_level,
            )
        });
        header.ref_global_motion = primary_picture
            .map_or([crate::global_motion::IDENTITY_HEADER; 7], |p| {
                p.global_motion
            });
        if self.enable_global_motion
            && mode
                .and_then(|mode| mode.hd)
                .is_none_or(|hd| !hd.disable_global_motion_search)
        {
            let threshold = mode
                .and_then(|mode| mode.hd)
                .map_or(0, |hd| hd.global_motion_error_advantage_level);
            let search = crate::global_motion::GlobalMotionSearch::new(
                planes.y,
                (cfg.width, cfg.height),
                cfg.bit_depth,
                cfg.cpu_used,
                threshold,
                opts.stop,
            )
            .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
            let boosted = matches!(update_type, FrameUpdateType::Gf | FrameUpdateType::Arf);
            let mut candidates = std::array::from_fn::<_, 2, _>(|_| {
                smallvec::SmallVec::<[(usize, &ReferencePicture); 7]>::new()
            });
            // With recoding disabled, global motion visits aliased named
            // references even though the block search deduplicates them.
            for index in (0..7).rev() {
                let reference = picture(index)?;
                if reference.map.disp_order != order
                    && reference.map.pyr_level <= i32::from(pyramid_level)
                    && (!boosted || !matches!(index, 1 | 2 | 5))
                {
                    candidates[usize::from(reference.map.disp_order > order)]
                        .push((index, reference));
                }
            }
            let closest = if candidates[1].is_empty() {
                [2, 0]
            } else {
                [1, 1]
            };
            for (mut direction, closest_count) in candidates.into_iter().zip(closest) {
                direction.sort_by_key(|&(_, reference)| order.abs_diff(reference.map.disp_order));
                if !boosted {
                    direction.truncate(closest_count);
                }
                for (index, reference) in direction {
                    let previous = &header.ref_global_motion[index];
                    let model = search
                        .trial(
                            &reference.frame,
                            previous,
                            header.allow_high_precision_mv,
                            opts.stop,
                        )
                        .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
                    header.global_motion[index] = aom_dsp::entropy::header::WarpedMotionParams {
                        wmtype: model.wmtype,
                        wmmat: model.wmmat,
                    };
                    if model.wmtype <= crate::global_motion::TRANSLATION
                        && (cfg.cpu_used >= 3 || !boosted)
                    {
                        break;
                    }
                }
            }
        }
        header.might_allow_ref_frame_mvs = self.enable_reference_mvs;
        header.allow_ref_frame_mvs = self.enable_reference_mvs
            && mode
                .and_then(|mode| mode.hd)
                .is_none_or(|hd| hd.reference_frame_mvs_level != 2);
        let (mi_rows, mi_cols) = (
            (cfg.height.div_ceil(8) * 2) as i32,
            (cfg.width.div_ceil(8) * 2) as i32,
        );
        let bound = refs.map(|index| {
            self.map[index as usize]
                .as_ref()
                .map(|picture| MotionFieldReference {
                    order_hint: picture.frame.order_hint,
                    ref_order_hints: picture.ref_order_hints,
                    mvs: &picture.motion,
                    mi_rows,
                    mi_cols,
                    intra_only: picture.motion.is_empty(),
                })
        });
        let mut order_hints = [0; 8];
        for (hint, picture) in order_hints[1..].iter_mut().zip(bound) {
            *hint = picture.map_or(0, |picture| picture.order_hint);
        }
        let order_hint = header.prefix.order_hint;
        let bits = header.prefix.order_hint_bits_minus_1;
        let offsets = order_hints.map(|hint| get_relative_dist(true, bits, order_hint, hint));
        let temporal_cells = header
            .allow_ref_frame_mvs
            .then(|| setup_motion_field(bits, order_hint, mi_rows, mi_cols, &bound));
        let mut temporal = temporal_cells.as_ref().map(|cells| TplField {
            cells,
            stride: ((mi_cols + 1) >> 1) as usize,
            cur_offset: offsets,
        });
        if header.allow_ref_frame_mvs
            && mode
                .and_then(|mode| mode.hd)
                .is_some_and(|hd| hd.reference_frame_mvs_level == 1)
            && let Some((tpl, index)) = tpl
        {
            let models =
                header
                    .global_motion
                    .map(|model| aom_dsp::inter::warp::WarpedMotionParams {
                        wmtype: model.wmtype,
                        wmmat: model.wmmat,
                        ..Default::default()
                    });
            if tpl.should_disable_reference_mvs(
                index,
                temporal,
                &models,
                (qindex, cfg.cpu_used),
                (
                    header.allow_high_precision_mv,
                    header.cur_frame_force_integer_mv,
                ),
            ) {
                header.allow_ref_frame_mvs = false;
                temporal = None;
            }
        }
        let frame_motion = Some(FrameMotionInput {
            side: offsets.map(|offset| match offset.cmp(&0) {
                std::cmp::Ordering::Less => 1,
                std::cmp::Ordering::Equal => -1,
                std::cmp::Ordering::Greater => 0,
            }),
            order_offsets: offsets,
            reference_pruning: reference_pruning(
                (cfg.cpu_used, rd_update),
                cfg.width.min(cfg.height),
                offsets,
                &prediction_refs,
                std::array::from_fn(|r| {
                    self.map[refs[r] as usize]
                        .as_ref()
                        .map_or(255, |reference| reference.base_qindex)
                }),
            ),
            temporal,
            skip_mode_refs: crate::inter_rd::skip_mode::reference_pair(offsets, &prediction_refs),
        });
        // The header flag is present even when search declines skip mode,
        // provided the order hints admit a pair and reference mode is mixed.
        header.skip_mode_allowed = offsets[1..]
            .iter()
            .copied()
            .filter(|&offset| offset > 0)
            .min()
            .is_some_and(|nearest_past| {
                offsets[1..]
                    .iter()
                    .any(|&offset| offset < 0 || offset > nearest_past)
            });
        let min_reference_luma = refs
            .into_iter()
            .filter_map(|index| self.map[index as usize].as_ref())
            .fold([63; 2], |min, reference| {
                std::array::from_fn(|i| min[i].min(reference.luma_filter_level[i]))
            });
        let packed = pack_lowdelay_p_with_context(
            planes,
            &mut header,
            InterFrameSettings {
                dims: (cfg.width, cfg.height),
                subsampling: (cfg.ss_x, cfg.ss_y),
                bd: cfg.bit_depth,
                cpu_used: cfg.cpu_used,
                sharpness: cfg.quality.sharpness,
                enable_filter_intra: cfg.tools.enable_filter_intra,
                enable_intra_edge_filter: cfg.tools.enable_intra_edge_filter,
                enable_global_motion: self.enable_global_motion,
                enable_obmc: self.enable_obmc,
                enable_palette: cfg.enable_palette,
                do_border_pad: cfg.quality.sharpness != 3,
            },
            InterFrameInput {
                references: &prediction_refs,
                previous_lf: &self.previous_lf,
                low_complexity_decode: mode.as_ref(),
                keep_reference: true,
                stop: opts.stop,
                primary,
                lf_context: Some(crate::lf_search::InterFilterContext {
                    pyramid_level,
                    min_reference_luma,
                }),
                update_type: rd_update,
                frame_motion,
                lookahead: tpl.map(|(params, index)| {
                    let rdmult = crate::rd::LookaheadInterRdmult {
                        update_type: rd_update,
                        layer_depth: depth,
                        boost_index: plan
                            .boost_index
                            .unwrap_or_else(|| params.low_delay_boost_index()),
                    };
                    (params, index, rdmult)
                }),
                tx_type_probs: (cfg.cpu_used >= 2 && cfg.width.min(cfg.height) >= 480)
                    .then(|| self.tx_type_probs.for_role(rd_update)),
            },
        )
        .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
        let frame = packed
            .reference
            .ok_or_else(|| at!(KeyFrameError::InternalInvariant("missing P reconstruction")))?;
        if let Some(context) = &packed.context {
            self.last_motion_cdfs = context.motion_cdfs();
        }
        self.motion_stats = packed.motion_stats;
        if let Some(counts) = packed.tx_type_counts.as_deref() {
            self.tx_type_probs.update(rd_update, counts);
        }
        let updated = Arc::new(ReferencePicture {
            map: RefFrameMapPair {
                pyr_level: i32::from(pyramid_level),
                disp_order: order,
            },
            frame,
            context: packed.context,
            luma_filter_level: header.loopfilter.filter_level,
            ref_order_hints: order_hints,
            global_motion: header.global_motion,
            motion: packed.stored_motion,
            base_qindex: header.quant.base_qindex,
        });
        let mut unit = if show {
            temporal_delimiter_obu()
        } else {
            Vec::new()
        };
        unit.extend(assemble_obu_frame_single_tile(
            &header,
            0,
            &packed.tile,
            false,
            0,
        ));
        for (i, slot) in self.map.iter_mut().enumerate() {
            if flags & (1 << i) != 0 {
                *slot = Some(Arc::clone(&updated));
            }
        }
        if let Some(slot) = refresh_ref_frame_map(flags) {
            self.context_slots[context_type] = slot as i32;
        }
        self.previous_lf = packed.loopfilter_seed;
        if show && self.previous_screen_source.is_some() {
            self.previous_screen_source = Some(Arc::from(planes.y));
        }
        self.next_display_order = next_order;
        if update_type == FrameUpdateType::Lf {
            self.avg_inter_qindex = (3 * self.avg_inter_qindex + qindex + 2) >> 2;
        }
        Ok(unit)
    }

    fn show_existing(&mut self, source: &RefFrame) -> Result<Vec<u8>, At<KeyFrameError>> {
        use aom_dsp::entropy::header::{FrameHeaderPrefix, write_frame_header_prefix};
        use aom_dsp::entropy::leb128::uleb_encode;
        use aom_dsp::entropy::obu::write_obu_header;
        use aom_dsp::entropy::wb::WriteBitBuffer;

        let slot = self
            .map
            .iter()
            .rposition(|slot| {
                slot.as_ref()
                    .is_some_and(|picture| picture.map.disp_order == source.order_hint)
            })
            .ok_or_else(|| {
                at!(KeyFrameError::InternalInvariant(
                    "missing overlay reference"
                ))
            })?;
        let next_order = self
            .next_display_order
            .checked_add(1)
            .ok_or_else(|| at!(KeyFrameError::Unsupported("video order limit")))?;
        let mut wb = WriteBitBuffer::new();
        write_frame_header_prefix(
            &mut wb,
            &FrameHeaderPrefix {
                show_existing_frame: true,
                existing_fb_idx_to_show: slot as i32,
                ..Default::default()
            },
        );
        wb.add_trailing_bits();
        let mut unit = temporal_delimiter_obu();
        unit.extend(write_obu_header(3, false, true, 0));
        unit.extend(uleb_encode(wb.bytes().len() as u64, 8).expect("frame header length fits"));
        unit.extend_from_slice(wb.bytes());
        if self.previous_screen_source.is_some() {
            self.previous_screen_source = Some(Arc::from(source.y.as_slice()));
        }
        self.next_display_order = next_order;
        Ok(unit)
    }

    fn golden_qindex(&self, order: i32) -> i32 {
        use crate::ratectrl::{
            FrameQParams, RcMode, RcState, SuperresMode, pick_q_and_bounds_q_mode,
        };
        let cfg = &self.cfg;
        let cq = base_qindex_lowdelay_p_from_cq(cfg.cq_level);
        let frame = FrameQParams {
            bit_depth: cfg.bit_depth,
            coded_width: cfg.width as i32,
            coded_height: cfg.height as i32,
            width: cfg.width as i32,
            height: cfg.height as i32,
            rtc_mode: false,
            screen_content: false,
            superres_mode: SuperresMode::None,
            superres_denom: 8,
            large_scale: false,
            refresh_golden: true,
            refresh_alt_ref: false,
        };
        let rate = RcState {
            gfu_boost: 2000,
            avg_frame_qindex_inter: self.avg_inter_qindex,
            frames_to_key: self.frame_limit.map_or(i32::MAX, |limit| limit - order),
            frames_since_key: order,
            best_quality: 0,
            worst_quality: 255,
            ..Default::default()
        };
        pick_q_and_bounds_q_mode(
            &frame,
            &rate,
            RcMode::Q,
            cq,
            cq,
            false,
            FrameUpdateType::Gf,
            0,
            0,
            0,
        )
        .q
    }
}
