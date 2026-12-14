//! Serial coding order and reference updates for fixed-length GOOD groups.

use std::collections::VecDeque;

use super::filter::{AltRefFilter, filter_reference, group_boost};
use super::{FramePlan, LookaheadGoodEncoder, LowDelayGoodEncoder, MAX_KEYFRAME_FUTURE};
use crate::inter_frame::RefFrame;
use crate::inter_partition::InterPartitionModel;
use crate::key_frame::{EncodeConfig, KeyFrameError, KeyFramePlanes, temporal_delimiter_obu};
use crate::rc::base_qindex_lowdelay_p_from_cq;
use crate::ref_gop::FrameUpdateType;
use crate::temporal_filter::{check_show_filtered_frame, filter_keyframe};
use crate::tpl_model::TplDepStats;
use whereat::{At, at};

pub(super) struct AltRefLookahead {
    interval: i32,
    max_layers: u8,
    sources: VecDeque<RefFrame>,
    output: VecDeque<Vec<u8>>,
    previous_reference: Option<(RefFrame, RefFrame)>,
    filter: Option<AltRefFilter>,
}

impl AltRefLookahead {
    pub(super) fn new(interval: u8, max_layers: u8) -> Result<Self, At<KeyFrameError>> {
        if !(4..=32).contains(&interval) || !(1..=5).contains(&max_layers) {
            return Err(at!(KeyFrameError::Unsupported(
                "alternate-reference GOP needs a 4–32 frame interval and 1–5 layers"
            )));
        }
        Ok(Self {
            interval: i32::from(interval),
            max_layers,
            sources: VecDeque::new(),
            output: VecDeque::new(),
            previous_reference: None,
            filter: None,
        })
    }

    pub(super) fn started(&self) -> bool {
        !self.sources.is_empty() || self.previous_reference.is_some()
    }

    pub(super) fn queued(&self) -> i32 {
        self.sources.len() as i32
    }

    pub(super) fn key_filter_neighbors(&self) -> usize {
        self.filter
            .as_ref()
            .map_or(self.interval as usize, |filter| filter.lag - 1)
            .min(MAX_KEYFRAME_FUTURE)
    }

    pub(super) fn enable_temporal_filter(&mut self, lag: u8) -> Result<(), At<KeyFrameError>> {
        if !(self.interval + 1..=48).contains(&i32::from(lag)) {
            return Err(at!(KeyFrameError::Unsupported(
                "temporal filter lag needs to be between the GOP interval plus one and 48"
            )));
        }
        self.filter = Some(AltRefFilter::new(lag));
        Ok(())
    }

    pub(super) fn filters(&self) -> bool {
        self.filter.is_some()
    }

    pub(super) fn allocation_bytes(&self, width: u64, height: u64, pixels: u64, grid: u64) -> u64 {
        let slots = self.interval as u64 + 1;
        let filter = self.filter.as_ref().map_or(0, |filter| {
            let queue = filter.lag as u64 - slots;
            (queue + 3) * pixels * 6
                + 8 * pixels * 2
                + 4 * InterPartitionModel::allocation_bytes(width, height)
        });
        (slots * 5 + 8) * pixels * 6 + 2 * slots * grid * size_of::<TplDepStats>() as u64 + filter
    }

    pub(super) fn encode(
        &mut self,
        encoder: &mut LowDelayGoodEncoder,
        source: RefFrame,
        keyframe_filter: bool,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        let next_first_pass = if let Some(filter) = &mut self.filter {
            let mut first_pass = filter.first_pass.clone();
            let time = |order: f64| (order * 10_000_000.0 / encoder.fps) as i64;
            let order = f64::from(source.order_hint);
            let duration = time(order + 1.0) - time(order);
            let stats = opts
                .with_resolved_pulse(|pulse| {
                    first_pass.analyze(&source, &encoder.cfg, duration, pulse)
                })
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?;
            filter
                .stats
                .push_back(crate::pass2_model::FirstpassStats::from_lookahead(stats));
            Some(first_pass)
        } else {
            None
        };
        self.sources.push_back(source);
        if let Err(error) = self.populate(encoder, keyframe_filter, false, opts) {
            self.sources.pop_back();
            if let Some(filter) = &mut self.filter {
                filter.stats.pop_back();
            }
            return Err(error);
        }
        if let (Some(filter), Some(first_pass)) = (&mut self.filter, next_first_pass) {
            filter.first_pass = first_pass;
        }
        Ok(self.output.pop_front())
    }

    pub(super) fn finish(
        &mut self,
        encoder: &mut LowDelayGoodEncoder,
        keyframe_filter: bool,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<Vec<u8>>, At<KeyFrameError>> {
        self.populate(encoder, keyframe_filter, true, opts)?;
        Ok(self.output.pop_front())
    }

    fn populate(
        &mut self,
        encoder: &mut LowDelayGoodEncoder,
        keyframe_filter: bool,
        finishing: bool,
        opts: &EncodeConfig<'_>,
    ) -> Result<(), At<KeyFrameError>> {
        if !self.output.is_empty() || self.sources.is_empty() {
            return Ok(());
        }
        let start = encoder.next_display_order;
        let interval = self.interval + i32::from(start == 0);
        let length = encoder
            .frame_limit
            .map_or(interval, |limit| interval.min(limit - start));
        let needed = self.filter.as_ref().map_or(length, |filter| {
            let lag = filter.lag as i32;
            encoder
                .frame_limit
                .map_or(lag, |limit| lag.min(limit - start))
        });
        if !finishing && self.queued() < needed {
            return Ok(());
        }
        let length = length.min(self.queued());
        let plans = group_plan(start, length, interval, self.max_layers);
        let mut staged = encoder.snapshot();
        if finishing {
            staged.frame_limit = Some(start + self.queued());
        }
        let filtered_key = if start == 0 && (keyframe_filter || self.filters()) && length >= 2 {
            let future: Vec<_> = self
                .sources
                .iter()
                .skip(1)
                .take(self.key_filter_neighbors())
                .collect();
            Some(
                opts.with_resolved_pulse(|pulse| {
                    filter_keyframe(
                        &self.sources[0],
                        &future,
                        &encoder.cfg,
                        base_qindex_lowdelay_p_from_cq(encoder.cfg.cq_level),
                        pulse,
                    )
                })
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?,
            )
        } else {
            None
        };
        let stats = self.filter.as_ref().map(AltRefFilter::correlation_stats);
        let filtered_arf = if let Some(stats) = stats.as_deref()
            && let Some(plan) = plans
                .iter()
                .find(|plan| plan.update == FrameUpdateType::Arf)
        {
            Some(
                opts.with_resolved_pulse(|pulse| {
                    filter_reference(
                        encoder,
                        &self.sources,
                        stats,
                        0,
                        (plan.display_order - start) as usize,
                        false,
                        pulse,
                    )
                })
                .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?,
            )
        } else {
            None
        };
        let sources: Vec<_> = plans
            .iter()
            .map(|&plan| {
                let source = &self.sources[(plan.display_order - start) as usize];
                let analysis = match plan.update {
                    FrameUpdateType::Kf => filtered_key.as_ref().map_or(source, |(frame, _)| frame),
                    FrameUpdateType::Arf => {
                        filtered_arf.as_ref().map_or(source, |(frame, _)| frame)
                    }
                    _ => source,
                };
                (plan, analysis)
            })
            .collect();
        let mut first_pass = stats.as_ref().map(|stats| {
            let boost = group_boost(
                encoder,
                stats,
                length,
                filtered_arf.is_some(),
                staged.frame_limit,
            );
            let graphics = start > 0
                && (stats[0].intra_skip_pct >= 0.15
                    || encoder
                        .key_header
                        .as_ref()
                        .is_some_and(|key| key.prefix.allow_screen_content_tools));
            (boost, graphics)
        });
        let group = opts.with_resolved_pulse(|pulse| {
            LookaheadGoodEncoder::analyze_group(
                encoder,
                &sources,
                self.previous_reference.as_ref(),
                first_pass
                    .as_ref()
                    .map(|(boost, graphics)| (boost.score, *graphics)),
                pulse,
            )
        })?;
        let mut new_output = VecDeque::with_capacity(length as usize);
        let mut hidden = Vec::new();
        let key_uses_filter = keyframe_filter
            && filtered_key
                .as_ref()
                .is_some_and(|(_, use_filtered)| *use_filtered);
        let mut show_filtered_arf = false;
        let mut run_group =
            |mut stages: Option<&mut how_far::Stages<'_>>| -> Result<(), At<KeyFrameError>> {
                for (index, &(mut plan, analysis)) in sources.iter().enumerate() {
                    plan.arnr_enabled = self.filter.is_some();
                    if let Some((boost, _)) = &mut first_pass {
                        if matches!(
                            plan.update,
                            FrameUpdateType::Kf | FrameUpdateType::Gf | FrameUpdateType::Arf
                        ) && group.stats.tpl_stats_ready(index as i32)
                        {
                            boost.combine_with_tpl(length, group.stats.frame_r0(index as i32));
                        }
                        plan.boost_index = Some((boost.score / 100).min(15));
                    }
                    let center = (plan.display_order - start) as usize;
                    let original = &self.sources[center];
                    let use_key_filter = key_uses_filter && plan.update == FrameUpdateType::Kf;
                    let mut source = if use_key_filter { analysis } else { original };
                    if plan.update == FrameUpdateType::Arf
                        && let Some((filtered, [sum, sse])) = &filtered_arf
                    {
                        let cfg = &encoder.cfg;
                        let qindex = group.stats.tpl_get_q_index(
                            index as i32,
                            base_qindex_lowdelay_p_from_cq(cfg.cq_level),
                            cfg.bit_depth,
                        );
                        show_filtered_arf = check_show_filtered_frame(
                            cfg.width as i32,
                            cfg.height as i32,
                            *sum,
                            *sse,
                            qindex,
                            cfg.bit_depth,
                            true,
                            false,
                        );
                        plan.showable = show_filtered_arf;
                        source = filtered;
                    }
                    let mut unit = if plan.update == FrameUpdateType::IntnlOverlay {
                        staged.show_existing(source)?
                    } else if plan.update == FrameUpdateType::Overlay && show_filtered_arf {
                        if let Some(stages) = stages.as_deref_mut() {
                            stages.skip();
                        }
                        staged.show_existing(source)?
                    } else {
                        let mut encode_one = |frame_opts: &EncodeConfig<'_>| {
                            // Only an internal ARF at least seven frames ahead is eligible.
                            let second_arf = if plan.update == FrameUpdateType::IntnlArf
                                && plan.display_order - staged.next_display_order >= 7
                                && let Some(stats) = stats.as_deref()
                            {
                                Some(
                                    frame_opts
                                        .with_resolved_pulse(|pulse| {
                                            filter_reference(
                                                &staged,
                                                &self.sources,
                                                stats,
                                                (staged.next_display_order - start) as usize,
                                                center,
                                                true,
                                                pulse,
                                            )
                                        })
                                        .map_err(|reason| at!(KeyFrameError::Cancelled(reason)))?
                                        .0,
                                )
                            } else {
                                None
                            };
                            let source = second_arf.as_ref().unwrap_or(source);
                            staged.encode_planned(
                                KeyFramePlanes::new(&source.y, &source.u, &source.v),
                                frame_opts,
                                Some((&group.stats, index as i32)),
                                use_key_filter.then_some(original.y.as_slice()),
                                Some(plan),
                            )
                        };
                        if let Some(stages) = stages.as_deref_mut() {
                            use enough::AsStopReason;
                            stages.run_classified(
                                |err: &At<KeyFrameError>| err.error().as_stop_reason().is_some(),
                                |stage_pulse| {
                                    let frame_opts = EncodeConfig {
                                        stop: None,
                                        pulse: Some(stage_pulse),
                                        ..*opts
                                    };
                                    encode_one(&frame_opts)
                                },
                            )?
                        } else {
                            encode_one(opts)?
                        }
                    };
                    if plan.hidden() {
                        hidden.append(&mut unit);
                    } else if hidden.is_empty() {
                        new_output.push_back(unit);
                    } else {
                        let mut temporal_unit = temporal_delimiter_obu();
                        temporal_unit.append(&mut hidden);
                        temporal_unit.extend_from_slice(&unit[temporal_delimiter_obu().len()..]);
                        new_output.push_back(temporal_unit);
                    }
                }
                Ok(())
            };
        opts.with_resolved_pulse(|pulse| {
            let specs: Vec<_> = pulse
                .map(|_| {
                    sources
                        .iter()
                        .filter(|(plan, _)| plan.update != FrameUpdateType::IntnlOverlay)
                        .map(|(plan, _)| {
                            let name = match plan.update {
                                FrameUpdateType::Kf => "key_frame",
                                FrameUpdateType::Gf => "gf_frame",
                                FrameUpdateType::Arf => "arf_frame",
                                FrameUpdateType::IntnlArf => "internal_arf",
                                FrameUpdateType::Overlay => "overlay_frame",
                                FrameUpdateType::Lf => "inter_frame",
                                FrameUpdateType::IntnlOverlay => unreachable!(),
                            };
                            how_far::PhaseSpec::new(name, 1, how_far::Total::Unknown)
                        })
                        .collect()
                })
                .unwrap_or_default();
            if let Some(pulse) = pulse
                && !specs.is_empty()
            {
                use enough::AsStopReason;
                use how_far::Complete;
                how_far::Stages::new(pulse, &specs).complete_with_classified(
                    |err: &At<KeyFrameError>| err.error().as_stop_reason().is_some(),
                    |stages| run_group(Some(stages)),
                )
            } else {
                run_group(None)
            }
        })?;
        debug_assert!(hidden.is_empty());
        debug_assert_eq!(new_output.len(), length as usize);
        let previous_source = self
            .sources
            .drain(..length as usize)
            .next_back()
            .expect("at least one source");
        if let Some(filter) = &mut self.filter {
            filter.stats.drain(..length as usize);
        }
        let previous_source = filtered_arf.map_or(previous_source, |(frame, _)| frame);
        self.previous_reference = Some((previous_source, group.last_recon));
        *encoder = staged;
        self.output = new_output;
        Ok(())
    }
}

fn group_plan(start: i32, length: i32, interval: i32, max_layers: u8) -> Vec<FramePlan> {
    let mut plan = Vec::new();
    let end = start + length;
    let first_inter = start + i32::from(start == 0);
    if start == 0 {
        plan.push(frame(0, FrameUpdateType::Kf, 0));
    }
    if length < interval {
        // set_ld_layer_depth for the final group, including a shown key frame
        // when the entire sequence fits in this group.
        let max_depth = i32::BITS - (length - 1).leading_zeros();
        plan.extend((first_inter..end).map(|order| {
            let depth = max_depth.saturating_sub((order - start).trailing_zeros().min(6)) as u8;
            frame(order, FrameUpdateType::Lf, depth)
        }));
        return plan;
    }
    let last = end - 1;
    plan.push(frame(last, FrameUpdateType::Arf, 1));
    let max_depth = schedule_layers(&mut plan, first_inter, last, 2, max_layers);
    plan.push(frame(last, FrameUpdateType::Overlay, 6));
    for entry in &mut plan {
        if entry.layer_depth == 6 {
            entry.pyramid_level = max_depth;
        }
    }
    plan
}

fn frame(display_order: i32, update: FrameUpdateType, layer_depth: u8) -> FramePlan {
    FramePlan {
        display_order,
        update,
        layer_depth,
        pyramid_level: layer_depth.max(1),
        showable: true,
        boost_index: None,
        arnr_enabled: false,
    }
}

fn schedule_layers(plan: &mut Vec<FramePlan>, start: i32, end: i32, depth: u8, allowed: u8) -> u8 {
    if depth > allowed || end - start < 3 {
        plan.extend((start..end).map(|order| frame(order, FrameUpdateType::Lf, 6)));
        return depth;
    }
    let middle = start + (end - start - 1) / 2;
    plan.push(frame(middle, FrameUpdateType::IntnlArf, depth));
    let left = schedule_layers(plan, start, middle, depth + 1, allowed);
    plan.push(frame(middle, FrameUpdateType::IntnlOverlay, depth));
    let right = schedule_layers(plan, middle + 1, end, depth + 1, allowed);
    left.max(right)
}
