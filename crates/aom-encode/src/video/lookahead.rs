use whereat::{At, at};

use crate::inter_frame::RefFrame;
use crate::inter_partition::InterPartitionModel;
use crate::intrabc_search::SiteCfg;
use crate::key_frame::{
    EncodeConfig, EncodeEstimate, KeyFrameError, KeyFramePlanes, validate_planes,
};
use crate::rc::base_qindex_lowdelay_p_from_cq;
use crate::rd::{self, EncMode, TuneMetric};
use crate::ref_gop::{
    FrameType, FrameUpdateType, RefFrameMapPair, RefbufState, get_ref_frames,
    get_refresh_frame_flags, refresh_ref_frame_map,
};
use crate::temporal_filter::{MAX_KEYFRAME_FUTURE, TF_BLOCK_DIM, filter_keyframe};
use crate::tpl_model::{
    INTER_REFS_PER_FRAME, TplAnalysisConfig, TplDepStats, TplParams,
    analyze_single_reference_frame_pulse,
};

use super::{
    FramePlan, GoodVideoConfig, LowDelayGoodEncoder, REFERENCE_PRIORITY, REFERENCE_SLOTS,
    limit_good_references,
};

mod hierarchy;
use hierarchy::AltRefLookahead;
mod filter;

const GROUP_LENGTH: i32 = 2;

/// A one-pass, single-tile GOOD encoder with fixed-quality encoding and TPL
/// at speeds 1 through 3. Input is displayed in submission order. The default
/// two-frame GOPs queue one frame. Use [`Self::set_alt_ref_gop`] to configure
/// larger groups with hidden alternate references.
pub struct LookaheadGoodEncoder {
    encoder: LowDelayGoodEncoder,
    pending: Option<RefFrame>,
    group: Option<TplGroup>,
    previous_group_reference: Option<(RefFrame, RefFrame)>,
    filter_keyframe: bool,
    alt_ref: Option<AltRefLookahead>,
    flushed: bool,
}

struct TplGroup {
    stats: TplParams,
    last_recon: RefFrame,
}

impl LookaheadGoodEncoder {
    /// Queue a zenpixels planar frame with the stream's fixed format.
    #[cfg(feature = "zenpixels")]
    pub fn encode_planar(
        &mut self,
        pixels: &zenpixels::PlanarView<'_>,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        let (planes, opts) = crate::pixels::prepare_planar(
            pixels,
            &self.encoder.cfg,
            opts,
            self.estimate().peak_memory_bytes,
        )?;
        self.encode(planes.as_planes(), &opts)
    }
    /// Start a stream with a two-frame lookahead window.
    /// The group can begin once two source frames have been submitted. The
    /// pending picture is encoded by [`Self::finish`] when the input ends.
    pub fn new(config: GoodVideoConfig) -> Result<Self, At<KeyFrameError>> {
        if !(1..=3).contains(&config.frame.cpu_used) {
            return Err(at!(KeyFrameError::Unsupported(
                "GOOD lookahead speed must be 1 through 3"
            )));
        }
        let mut encoder = LowDelayGoodEncoder::new(config)?;
        encoder.max_gf_interval = GROUP_LENGTH;
        Ok(Self {
            encoder,
            pending: None,
            group: None,
            previous_group_reference: None,
            filter_keyframe: false,
            alt_ref: None,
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

    /// Enable the key-frame temporal filter using the queued future frames.
    /// Call before submitting input.
    pub fn set_keyframe_temporal_filter(&mut self, enabled: bool) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        self.filter_keyframe = enabled;
        Ok(())
    }

    /// Use a fixed golden-frame interval and up to `max_layers` layers of
    /// alternate references. Call before submitting input. The interval is
    /// 4–32 displayed frames and the number of layers is 1–5. The encoder
    /// buffers a complete group before emitting its temporal units.
    pub fn set_alt_ref_gop(
        &mut self,
        interval: u8,
        max_layers: u8,
    ) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        self.alt_ref = Some(AltRefLookahead::new(interval, max_layers)?);
        Ok(())
    }

    /// Apply the GOOD temporal filter to alternate references. The default
    /// libaom filter uses up to seven frames before its content adjustments.
    /// Configure the alternate-reference GOP first, then set its source queue
    /// length to at least the GOP interval plus one and at most 48 frames.
    /// Call before submitting input.
    pub fn set_alt_ref_temporal_filter(
        &mut self,
        lag_in_frames: u8,
    ) -> Result<(), At<KeyFrameError>> {
        self.check_tool_change()?;
        let alt_ref = self.alt_ref.as_mut().ok_or_else(|| {
            at!(KeyFrameError::Unsupported(
                "configure an alternate-reference GOP before its temporal filter"
            ))
        })?;
        alt_ref.enable_temporal_filter(lag_in_frames)
    }

    fn check_tool_change(&self) -> Result<(), At<KeyFrameError>> {
        if self.pending.is_some()
            || self.flushed
            || self.alt_ref.as_ref().is_some_and(AltRefLookahead::started)
        {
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
        let filter_bytes = if self.filter_keyframe
            || self.alt_ref.as_ref().is_some_and(AltRefLookahead::filters)
        {
            let block = TF_BLOCK_DIM as u64;
            let neighbors = self
                .alt_ref
                .as_ref()
                .map_or(1, |alt_ref| alt_ref.key_filter_neighbors());
            2 * w.next_multiple_of(block) * h.next_multiple_of(block) * 6
                + 3 * block * block * 8
                + neighbors as u64 * InterPartitionModel::allocation_bytes(w, h)
        } else {
            0
        };
        EncodeEstimate {
            peak_memory_bytes: self.encoder.estimate().peak_memory_bytes
                + 8 * padded_pixels * 6
                + u64::from(INTER_REFS_PER_FRAME as u32)
                    * InterPartitionModel::allocation_bytes(w, h)
                + GROUP_LENGTH as u64 * grid * size_of::<TplDepStats>() as u64
                + filter_bytes
                + self.alt_ref.as_ref().map_or(0, |alt_ref| {
                    alt_ref.allocation_bytes(w, h, padded_pixels, grid)
                }),
        }
    }

    /// Queue one source frame and return the next temporal unit when available.
    /// `Ok(None)` means the frame was accepted and no output is ready yet.
    /// An error leaves the pending pictures and reference state intact, so
    /// the caller can retry with the same frame.
    pub fn encode(
        &mut self,
        planes: KeyFramePlanes<'_>,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        let queued = self
            .alt_ref
            .as_ref()
            .map_or(i32::from(self.pending.is_some()), AltRefLookahead::queued);
        let order = self
            .encoder
            .next_display_order
            .checked_add(queued)
            .ok_or_else(|| at!(KeyFrameError::Unsupported("video order limit")))?;
        if self.flushed || self.encoder.frame_limit.is_some_and(|limit| order >= limit) {
            return Err(at!(KeyFrameError::Unsupported("video frame limit reached")));
        }
        let cfg = &self.encoder.cfg;
        cfg.check_limits(&opts.limits).map_err(|error| at!(error))?;
        opts.check_alloc_budget(self.estimate().peak_memory_bytes)
            .map_err(|error| at!(error))?;
        validate_planes(planes, cfg).map_err(|error| at!(error))?;
        opts.check_stop().map_err(|error| at!(error))?;
        let (cw, ch) = if cfg.monochrome {
            (0, 0)
        } else {
            (
                cfg.width.div_ceil(1 << cfg.ss_x),
                cfg.height.div_ceil(1 << cfg.ss_y),
            )
        };
        let [y, u, v] = if planes.has_strides() {
            let mut owned = [Vec::new(), Vec::new(), Vec::new()];
            for (plane, layout) in owned
                .iter_mut()
                .zip(planes.layout(cfg))
                .take(cfg.num_planes())
            {
                *plane = crate::key_frame::copy_plane(layout, opts).map_err(|err| at!(err))?;
            }
            owned
        } else if cfg.monochrome {
            [planes.y.to_vec(), Vec::new(), Vec::new()]
        } else {
            [planes.y.to_vec(), planes.u.to_vec(), planes.v.to_vec()]
        };
        let source = RefFrame::new(y, u, v, cfg.width, cw, cfg.width, cfg.height, cw, ch, order);
        if let Some(alt_ref) = self.alt_ref.as_mut() {
            return alt_ref.encode(&mut self.encoder, source, self.filter_keyframe, opts);
        }
        let unit = self.encode_pending(Some(&source), opts)?;
        self.pending = Some(source);
        Ok(unit)
    }

    /// Finish the stream and return the next pending temporal unit.
    /// Call until this returns `Ok(None)`. After the first successful call,
    /// the encoder accepts only further calls to `finish`. Retry an error
    /// with fresh encode options when the cause has been resolved.
    pub fn finish(
        &mut self,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        let peak_memory = self.estimate().peak_memory_bytes;
        if let Some(alt_ref) = &mut self.alt_ref {
            opts.check_alloc_budget(peak_memory)
                .map_err(|error| at!(error))?;
            let result = alt_ref.finish(&mut self.encoder, self.filter_keyframe, opts)?;
            self.flushed = true;
            return Ok(result);
        }
        if self.pending.is_none() {
            self.flushed = true;
            return Ok(None);
        }
        opts.check_alloc_budget(peak_memory)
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
                opts.with_resolved_pulse(|pulse| {
                    filter_keyframe(
                        pending,
                        &[next],
                        &self.encoder.cfg,
                        base_qindex_lowdelay_p_from_cq(self.encoder.cfg.cq_level),
                        pulse,
                    )
                })
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?,
            )
        } else {
            None
        };
        let new_group = if index == 0 {
            let first_update = if pending.order_hint == 0 {
                FrameUpdateType::Kf
            } else {
                FrameUpdateType::Gf
            };
            let first = filtered.as_ref().map_or(pending, |(picture, _)| picture);
            let mut sources: smallvec::SmallVec<[(FramePlan, &RefFrame); 2]> =
                smallvec::smallvec![(
                    FramePlan {
                        display_order: pending.order_hint,
                        update: first_update,
                        layer_depth: 0,
                        pyramid_level: 1,
                        showable: true,
                        boost_index: None,
                        arnr_enabled: false,
                    },
                    first,
                )];
            if let Some(source) = next {
                sources.push((
                    FramePlan {
                        display_order: source.order_hint,
                        update: FrameUpdateType::Lf,
                        layer_depth: 1,
                        pyramid_level: 1,
                        showable: true,
                        boost_index: None,
                        arnr_enabled: false,
                    },
                    source,
                ));
            }
            Some(opts.with_resolved_pulse(|pulse| {
                Self::analyze_group(
                    &self.encoder,
                    &sources,
                    self.previous_group_reference.as_ref(),
                    None,
                    pulse,
                )
            })?)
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
            None,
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
        sources: &[(FramePlan, &RefFrame)],
        previous_group_reference: Option<&(RefFrame, RefFrame)>,
        first_pass: Option<(i32, bool)>,
        stop: Option<&dyn how_far::Pulse>,
    ) -> Result<TplGroup, At<KeyFrameError>> {
        let mut tpl = TplParams::default();
        tpl.set_tpl_stats_block_size();
        let first = sources[0].0;
        let key_group = first.update == FrameUpdateType::Kf;
        let cfg = &encoder.cfg;
        // init_gop_frames_for_tpl gets pframe_qindex from the leaf. A
        // one-frame final group retains the initial value of zero.
        let qindex = if sources
            .iter()
            .any(|(plan, _)| plan.update == FrameUpdateType::Lf)
        {
            base_qindex_lowdelay_p_from_cq(cfg.cq_level)
        } else {
            0
        };
        let base_rdmult = rd::av1_compute_rd_mult_based_on_qindex(
            cfg.bit_depth,
            first.rd_update(),
            qindex,
            TuneMetric::Psnr,
            EncMode::Good,
        );
        let rdmult = first_pass.map_or(base_rdmult, |(boost, _)| {
            rd::av1_compute_rd_mult(
                qindex,
                cfg.bit_depth,
                first.rd_update(),
                i32::from(first.layer_depth.min(6)),
                (boost / 100).min(15),
                if sources.len() == 1 && key_group {
                    rd::FrameType::Key
                } else {
                    rd::FrameType::NonKey
                },
                false,
                true,
                TuneMetric::Psnr,
                EncMode::Good,
            )
        });
        let mut cfg = TplAnalysisConfig::good(
            (cfg.width, cfg.height),
            cfg.bit_depth,
            cfg.cpu_used,
            qindex,
            (rdmult, base_rdmult / 6),
            (true, cfg.sb_size_128, cfg.tools.enable_intra_edge_filter),
            first_pass.is_some_and(|(_, graphics)| graphics),
        );
        // The first lookahead pass runs before the size-dependent speed-1
        // feature updates that switch this search to diamond on HD input.
        if key_group && encoder.cfg.cpu_used == 1 {
            cfg.search_method = SiteCfg::Nstep8Pt;
        }
        // Later first-pass-backed groups price TPL motion using the most
        // recently encoded frame's entropy context.
        if !key_group && first_pass.is_some() {
            cfg.motion_cdfs = encoder.last_motion_cdfs;
        }
        let mut pairs = encoder.reference_map_pairs();
        let previous_group_reference = previous_group_reference.filter(|(source, _)| {
            pairs
                .iter()
                .any(|pair| pair.disp_order == source.order_hint)
        });
        cfg.use_previous_group_reference = previous_group_reference.is_some();
        let mut mapped = std::array::from_fn::<_, REFERENCE_SLOTS, _>(|i| -(i as i32) - 1);
        let mut analyzed = Vec::with_capacity(sources.len());
        for (index, &(plan, source)) in sources.iter().enumerate() {
            let order = plan.display_order;
            let mut inputs = [None; INTER_REFS_PER_FRAME];
            let mut ref_map_index = [-1; 8];
            let frame_type = if order == 0 {
                FrameType::Key
            } else {
                FrameType::Inter
            };
            if matches!(
                plan.update,
                FrameUpdateType::Overlay | FrameUpdateType::IntnlOverlay
            ) {
                analyzed.push(None);
                tpl.frames.push(Default::default());
                continue;
            }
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
                            sources[reference as usize].1,
                            analyzed[reference as usize]
                                .as_ref()
                                .expect("coded reference"),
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
                if first_pass.is_some() && cfg.speed >= 2 {
                    let order_at = |name: usize| pairs[selected[name] as usize].disp_order;
                    limit_good_references(&mut inputs, cfg.speed, order.abs_diff(order_at(1)));
                    if !matches!(plan.update, FrameUpdateType::Arf | FrameUpdateType::Gf) {
                        for (reference, anchor) in [(1, 3), (2, 3), (4, 0), (5, 0)] {
                            if order_at(reference) < order_at(anchor) {
                                inputs[reference] = None;
                            }
                        }
                    }
                }
            }
            let (mut frame, recon) =
                analyze_single_reference_frame_pulse(source, inputs, &cfg, stop)
                    .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
            frame.ref_map_index = ref_map_index;
            let flags = get_refresh_frame_flags(
                &pairs,
                RefbufState::Update,
                frame_type,
                false,
                plan.update,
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
                    pyr_level: i32::from(plan.pyramid_level),
                    disp_order: order,
                };
                mapped[slot] = index as i32;
            }
            analyzed.push(Some(recon));
            tpl.frames.push(frame);
        }
        for i in (1..tpl.frames.len()).rev() {
            let frame = &tpl.frames[i];
            if frame.is_valid {
                tpl.mc_flow_synthesizer(i, frame.mi_rows, frame.mi_cols);
            }
        }
        tpl.ready = true;
        let last_recon = analyzed
            .into_iter()
            .flatten()
            .max_by_key(|picture| picture.order_hint)
            .expect("the current group contains a frame");
        Ok(TplGroup {
            stats: tpl,
            last_recon,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_monochrome_lookahead_skips_chroma_retention() {
        let (width, height) = (32, 32);
        let cfg = GoodVideoConfig::new(width, height, 8, 36).with_chroma_sampling(None);
        let y = (0..width * height)
            .map(|i| ((i * 7 + 13) & 255) as u16)
            .collect::<Vec<_>>();
        let dirty_chroma = vec![0xFFFFu16; 256];
        let opts = EncodeConfig::new();

        let mut clean = LookaheadGoodEncoder::new(cfg).unwrap();
        let mut dirty = LookaheadGoodEncoder::new(cfg).unwrap();
        assert!(
            clean
                .encode(KeyFramePlanes::new(&y, &[], &[]), &opts)
                .unwrap()
                .is_none()
        );
        assert!(
            dirty
                .encode(KeyFramePlanes::new(&y, &dirty_chroma, &dirty_chroma), &opts)
                .unwrap()
                .is_none()
        );

        let pending = dirty.pending.as_ref().expect("queued pending frame");
        assert!(pending.u.is_empty());
        assert!(pending.v.is_empty());
        assert_eq!(pending.u.capacity(), 0);
        assert_eq!(pending.v.capacity(), 0);

        let mut y2 = y.clone();
        y2[0] = y2[0].wrapping_add(17) & 255;
        let out_clean = clean
            .encode(KeyFramePlanes::new(&y2, &[], &[]), &opts)
            .unwrap()
            .unwrap();
        let out_dirty = dirty
            .encode(
                KeyFramePlanes::new(&y2, &dirty_chroma, &dirty_chroma),
                &opts,
            )
            .unwrap()
            .unwrap();
        assert_eq!(out_clean, out_dirty);
        assert_eq!(clean.finish(&opts).unwrap(), dirty.finish(&opts).unwrap());
    }
}
