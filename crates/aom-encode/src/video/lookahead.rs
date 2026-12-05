use std::num::NonZeroU32;

use whereat::{At, at};

use crate::inter_frame::RefFrame;
use crate::inter_partition::InterPartitionModel;
use crate::intrabc_search::SiteCfg;
use crate::key_frame::{
    EncodeConfig, EncodeEstimate, KeyFrameConfig, KeyFrameError, KeyFramePlanes, validate_planes,
};
use crate::rc::base_qindex_lowdelay_p_from_cq;
use crate::rd::{self, EncMode, TuneMetric};
use crate::ref_gop::{
    FrameType, FrameUpdateType, RefFrameMapPair, RefbufState, get_ref_frames,
    get_refresh_frame_flags, refresh_ref_frame_map,
};
use crate::temporal_filter::{TF_BLOCK_DIM, filter_with_next_frame};
use crate::tpl_model::{
    INTER_REFS_PER_FRAME, TplAnalysisConfig, TplDepStats, TplParams, analyze_single_reference_frame,
};

use super::{LowDelayGoodEncoder, REFERENCE_PRIORITY, REFERENCE_SLOTS};

const GROUP_LENGTH: i32 = 2;

/// A one-pass GOOD encoder with one queued frame and two-frame GOPs. Input is
/// displayed in submission order. Uses single-tile, fixed-quality encoding
/// with TPL at speeds 1 through 3.
pub struct LookaheadGoodEncoder {
    encoder: LowDelayGoodEncoder,
    pending: Option<RefFrame>,
    group: Option<TplGroup>,
    previous_group_reference: Option<(RefFrame, RefFrame)>,
    filter_keyframe: bool,
    flushed: bool,
}

struct TplGroup {
    stats: TplParams,
    last_recon: RefFrame,
}

impl LookaheadGoodEncoder {
    /// Start a stream with a two-frame lookahead window.
    /// The group can begin once two source frames have been submitted. The
    /// pending picture is encoded by [`Self::finish`] when the input ends.
    pub fn new(
        cfg: KeyFrameConfig,
        fps: f64,
        low_complexity_decode: bool,
        frame_limit: Option<NonZeroU32>,
    ) -> Result<Self, At<KeyFrameError>> {
        if !(1..=3).contains(&cfg.cpu_used) {
            return Err(at!(KeyFrameError::Unsupported(
                "GOOD lookahead speed must be 1 through 3"
            )));
        }
        let mut encoder = LowDelayGoodEncoder::new(cfg, fps, low_complexity_decode, frame_limit)?;
        encoder.max_gf_interval = GROUP_LENGTH;
        Ok(Self {
            encoder,
            pending: None,
            group: None,
            previous_group_reference: None,
            filter_keyframe: false,
            flushed: false,
        })
    }

    /// Enable or disable temporal MV prediction before submitting input.
    pub fn set_reference_frame_mvs(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        self.encoder.set_reference_frame_mvs(enabled)
    }

    /// Enable or disable local warp before submitting input.
    pub fn set_warped_motion(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        self.encoder.set_warped_motion(enabled)
    }

    /// Enable or disable OBMC before submitting input.
    pub fn set_obmc(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        self.encoder.set_obmc(enabled)
    }

    /// Enable or disable global motion before submitting input.
    pub fn set_global_motion(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        self.encoder.set_global_motion(enabled)
    }

    /// Enable the key-frame temporal filter with the next source frame.
    /// Call before submitting input.
    pub fn set_keyframe_temporal_filter(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        self.filter_keyframe = enabled;
        Ok(())
    }

    fn check_tool_change(&self) -> Result<(), At<KeyFrameError>> {
        if self.pending.is_some() || self.flushed {
            return Err(at!(KeyFrameError::Unsupported(
                "frame tools are fixed after the first frame"
            )));
        }
        Ok(())
    }

    /// Estimate peak memory for the encoder, source queue and TPL pass.
    pub fn estimate(&self) -> EncodeEstimate {
        let cfg = &self.encoder.cfg;
        let (w, h) = (cfg.width as u64, cfg.height as u64);
        let padded_pixels = w.next_multiple_of(16) * h.next_multiple_of(16);
        let grid = (w.div_ceil(128) * 8) * (h.div_ceil(128) * 8);
        let filter_bytes = if self.filter_keyframe {
            let block = TF_BLOCK_DIM as u64;
            2 * w.next_multiple_of(block) * h.next_multiple_of(block) * 6 + 3 * block * block * 8
        } else {
            0
        };
        EncodeEstimate {
            peak_memory_bytes: self.encoder.estimate().peak_memory_bytes
                + 8 * padded_pixels * 6
                + u64::from(INTER_REFS_PER_FRAME as u32)
                    * InterPartitionModel::allocation_bytes(w, h)
                + GROUP_LENGTH as u64 * grid * size_of::<TplDepStats>() as u64
                + filter_bytes,
        }
    }

    /// Queue a source frame and emit the previous frame's temporal unit when
    /// available. An error leaves the pending picture and reference state intact.
    pub fn encode(
        &mut self,
        planes: KeyFramePlanes<'_>,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        let order = self
            .encoder
            .next_display_order
            .checked_add(i32::from(self.pending.is_some()))
            .ok_or_else(|| at!(KeyFrameError::Unsupported("video order limit")))?;
        if self.flushed || self.encoder.frame_limit.is_some_and(|limit| order >= limit) {
            return Err(at!(KeyFrameError::Unsupported("video frame limit reached")));
        }
        let cfg = &self.encoder.cfg;
        cfg.check_limits(&opts.limits).map_err(|error| at!(error))?;
        opts.check_alloc_budget(self.estimate().peak_memory_bytes)
            .map_err(|error| at!(error))?;
        validate_planes(planes, cfg).map_err(|error| at!(error))?;
        if let Some(stop) = opts.stop {
            stop.check()
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
        }
        let (cw, ch) = if cfg.monochrome {
            (0, 0)
        } else {
            (
                cfg.width.div_ceil(1 << cfg.ss_x),
                cfg.height.div_ceil(1 << cfg.ss_y),
            )
        };
        let source = RefFrame::new(
            planes.y.to_vec(),
            planes.u.to_vec(),
            planes.v.to_vec(),
            cfg.width,
            cw,
            cfg.width,
            cfg.height,
            cw,
            ch,
            order,
        );
        let unit = self.encode_pending(Some(&source), opts)?;
        self.pending = Some(source);
        Ok(unit)
    }

    /// Finish the stream and return its pending temporal unit, if any.
    pub fn finish(
        &mut self,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        if self.pending.is_none() {
            self.flushed = true;
            return Ok(None);
        }
        opts.check_alloc_budget(self.estimate().peak_memory_bytes)
            .map_err(|error| at!(error))?;
        let original_limit = self.encoder.frame_limit;
        self.encoder.frame_limit = self.encoder.next_display_order.checked_add(1);
        let result = self.encode_pending(None, opts);
        if result.is_ok() {
            self.pending = None;
            self.group = None;
            self.previous_group_reference = None;
            self.flushed = true;
        } else {
            self.encoder.frame_limit = original_limit;
        }
        result
    }

    fn encode_pending(
        &mut self,
        next: Option<&RefFrame>,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        let Some(pending) = &self.pending else {
            return Ok(None);
        };
        let index = pending.order_hint % GROUP_LENGTH;
        let filtered = if self.filter_keyframe
            && pending.order_hint == 0
            && let Some(next) = next
        {
            Some(
                filter_with_next_frame(
                    pending,
                    next,
                    &self.encoder.cfg,
                    base_qindex_lowdelay_p_from_cq(self.encoder.cfg.cq_level),
                    opts.stop,
                )
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?,
            )
        } else {
            None
        };
        let new_group = if index == 0 {
            Some(Self::analyze_group(
                &self.encoder,
                filtered.as_ref().map_or(pending, |(picture, _)| picture),
                next,
                self.previous_group_reference.as_ref(),
                opts.stop,
            )?)
        } else {
            None
        };
        let tpl = new_group
            .as_ref()
            .or(self.group.as_ref())
            .map(|g| (&g.stats, index));
        let coding_source = filtered.as_ref().filter(|(_, use_filtered)| *use_filtered);
        let source = coding_source.map_or(pending, |(picture, _)| picture);
        let unit = self.encoder.encode_planned(
            KeyFramePlanes::new(&source.y, &source.u, &source.v),
            opts,
            tpl,
            coding_source.map(|_| pending.y.as_slice()),
        )?;
        if index == 0 {
            self.group = new_group;
        } else if let Some(group) = self.group.take() {
            self.previous_group_reference = self.pending.take().map(|p| (p, group.last_recon));
        }
        Ok(Some(unit))
    }

    fn analyze_group(
        encoder: &LowDelayGoodEncoder,
        first: &RefFrame,
        next: Option<&RefFrame>,
        previous_group_reference: Option<&(RefFrame, RefFrame)>,
        stop: Option<&dyn enough::Stop>,
    ) -> Result<TplGroup, At<KeyFrameError>> {
        let mut tpl = TplParams::default();
        tpl.set_tpl_stats_block_size();
        let key_group = first.order_hint == 0;
        let update = if key_group {
            rd::FrameUpdateType::Kf
        } else {
            rd::FrameUpdateType::Gf
        };
        let cfg = &encoder.cfg;
        // init_gop_frames_for_tpl gets pframe_qindex from the leaf. A
        // one-frame final group retains the initial value of zero.
        let qindex = if next.is_some() {
            base_qindex_lowdelay_p_from_cq(cfg.cq_level)
        } else {
            0
        };
        let rdmult = rd::av1_compute_rd_mult_based_on_qindex(
            cfg.bit_depth,
            update,
            qindex,
            TuneMetric::Psnr,
            EncMode::Good,
        );
        let mut cfg = TplAnalysisConfig::good(
            (cfg.width, cfg.height),
            cfg.bit_depth,
            cfg.cpu_used,
            qindex,
            (rdmult, rdmult / 6),
            (true, cfg.sb_size_128, cfg.tools.enable_intra_edge_filter),
            false,
        );
        // The first lookahead pass runs before the size-dependent speed-1
        // feature updates that switch this search to diamond on HD input.
        if key_group && encoder.cfg.cpu_used == 1 {
            cfg.search_method = SiteCfg::Nstep8Pt;
        }
        let mut pairs = encoder.reference_map_pairs();
        let previous_group_reference = previous_group_reference.filter(|(source, _)| {
            pairs
                .iter()
                .any(|pair| pair.disp_order == source.order_hint)
        });
        cfg.use_previous_group_reference = previous_group_reference.is_some();
        let mut mapped = std::array::from_fn::<_, REFERENCE_SLOTS, _>(|i| -(i as i32) - 1);
        let mut analyzed = Vec::with_capacity(GROUP_LENGTH as usize);
        let sources = [Some(first), next];
        for (index, source) in sources.into_iter().flatten().enumerate() {
            let order = source.order_hint;
            let mut inputs = [None; INTER_REFS_PER_FRAME];
            let mut ref_map_index = [-1; 8];
            let frame_type = if order == 0 {
                FrameType::Key
            } else {
                FrameType::Inter
            };
            let update = if order == 0 {
                FrameUpdateType::Kf
            } else if index == 0 {
                FrameUpdateType::Gf
            } else {
                FrameUpdateType::Lf
            };
            if frame_type == FrameType::Inter {
                let selected = get_ref_frames(&pairs, order, None);
                let mut used = 0u8;
                for name in REFERENCE_PRIORITY {
                    let slot = selected[name] as usize;
                    if used & (1 << slot) != 0 {
                        continue;
                    }
                    let reference = mapped[slot];
                    ref_map_index[name] = reference;
                    if reference >= 0 {
                        inputs[name] = Some((
                            sources[reference as usize].expect("prior input"),
                            &analyzed[reference as usize],
                        ));
                    } else if let Some(picture) = encoder.map[slot].as_ref() {
                        inputs[name] = Some(
                            previous_group_reference
                                .filter(|(source, _)| picture.map.disp_order == source.order_hint)
                                .map_or((&picture.frame, &picture.frame), |(source, recon)| {
                                    (source, recon)
                                }),
                        );
                    }
                    used |= 1 << slot;
                }
            }
            let (mut frame, recon) = analyze_single_reference_frame(source, inputs, &cfg, stop)
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
            frame.ref_map_index = ref_map_index;
            let flags = get_refresh_frame_flags(
                &pairs,
                RefbufState::Update,
                frame_type,
                false,
                update,
                &[-1; REFERENCE_SLOTS],
                true,
                order,
                None,
            )
            .ok_or_else(|| {
                at!(KeyFrameError::InternalInvariant(
                    "no available TPL reference slot"
                ))
            })?;
            if let Some(slot) = refresh_ref_frame_map(flags) {
                pairs[slot] = RefFrameMapPair {
                    pyr_level: 1,
                    disp_order: order,
                };
                mapped[slot] = index as i32;
            }
            analyzed.push(recon);
            tpl.frames.push(frame);
        }
        for i in (1..tpl.frames.len()).rev() {
            let frame = &tpl.frames[i];
            tpl.mc_flow_synthesizer(i, frame.mi_rows, frame.mi_cols);
        }
        tpl.ready = true;
        let last_recon = analyzed.pop().expect("the current group contains a frame");
        Ok(TplGroup {
            stats: tpl,
            last_recon,
        })
    }
}
