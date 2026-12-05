use std::collections::VecDeque;

use super::LowDelayGoodEncoder;
use crate::firstpass::lookahead::LookaheadFirstPass;
use crate::inter_frame::RefFrame;
use crate::key_frame::KeyFrameConfig;
use crate::pass2_model::{
    ArfBoost, FirstpassStats, FrameInfo, alternate_reference_boost, estimate_coeff, estimate_noise,
    mark_flashes,
};
use crate::rc::base_qindex_lowdelay_p_from_cq;
use crate::temporal_filter::{filter_alt_ref, luma_noise};

pub(super) struct AltRefFilter {
    pub(super) lag: usize,
    pub(super) first_pass: LookaheadFirstPass,
    pub(super) stats: VecDeque<FirstpassStats>,
}

impl AltRefFilter {
    pub(super) fn new(lag: u8) -> Self {
        Self {
            lag: lag as usize,
            first_pass: LookaheadFirstPass::default(),
            stats: VecDeque::new(),
        }
    }

    pub(super) fn correlation_stats(&self) -> Vec<FirstpassStats> {
        let mut stats: Vec<_> = self.stats.iter().copied().collect();
        mark_flashes(&mut stats);
        estimate_noise(&mut stats);
        estimate_coeff(&mut stats);
        stats
    }
}

fn frame_info(cfg: &KeyFrameConfig) -> FrameInfo {
    let mb_rows = cfg.height.div_ceil(16) as i32;
    let mb_cols = cfg.width.div_ceil(16) as i32;
    FrameInfo {
        frame_width: cfg.width as i32,
        frame_height: cfg.height as i32,
        mb_rows,
        mb_cols,
        num_mbs: mb_rows * mb_cols,
        bit_depth: cfg.bit_depth,
    }
}

pub(super) fn group_boost(
    encoder: &LowDelayGoodEncoder,
    stats: &[FirstpassStats],
    length: i32,
    has_alt_ref: bool,
    end: Option<i32>,
) -> ArfBoost {
    let start = encoder.next_display_order;
    let key = i32::from(start == 0);
    let displayed_after_key = length - key;
    let (cursor, forward, backward) = if has_alt_ref {
        // accumulate_gop_stats reads the first group's key statistics before
        // the scan and leaves the cursor one past the next golden picture.
        let cursor = ((length + 1) as usize).min(stats.len());
        let forward = end.map_or(displayed_after_key, |end| {
            (end - start - length).clamp(0, displayed_after_key)
        });
        (cursor, forward, displayed_after_key)
    } else {
        (key as usize, displayed_after_key, 0)
    };
    let mut boost = alternate_reference_boost(
        stats,
        cursor,
        (0, forward, backward),
        encoder.avg_inter_qindex,
        &frame_info(&encoder.cfg),
        Some(length),
    );
    if !has_alt_ref {
        boost.score = boost.score.min(5400);
    }
    boost
}

pub(super) fn filter_reference(
    encoder: &LowDelayGoodEncoder,
    sources: &VecDeque<RefFrame>,
    stats: &[FirstpassStats],
    base: usize,
    center: usize,
    internal: bool,
    stop: Option<&dyn enough::Stop>,
) -> Result<(RefFrame, [i64; 2]), enough::StopReason> {
    let (before, after) = filter_window(encoder, sources, stats, base, center, internal);
    let before: Vec<_> = sources.range(center - before..center).collect();
    let after: Vec<_> = sources.range(center + 1..center + after + 1).collect();
    let cfg = &encoder.cfg;
    filter_alt_ref(
        &sources[center],
        &before,
        &after,
        cfg,
        base_qindex_lowdelay_p_from_cq(cfg.cq_level),
        stop,
    )
}

fn filter_window(
    encoder: &LowDelayGoodEncoder,
    sources: &VecDeque<RefFrame>,
    stats: &[FirstpassStats],
    base: usize,
    center: usize,
    internal: bool,
) -> (usize, usize) {
    let source = &sources[center];
    let max_before = center - base;
    let max_after = stats.len() - center - 1;
    let cfg = &encoder.cfg;
    let first_group = encoder.next_display_order == 0;
    let cursor = base + usize::from(first_group);
    // The filter requests forward boost samples using the number of pictures
    // available before the center, and backward samples using those after it.
    let boost = alternate_reference_boost(
        stats,
        cursor,
        (max_before as i32, max_before as i32, max_after as i32),
        encoder.avg_inter_qindex,
        &frame_info(cfg),
        None,
    );
    let allow_screen_content = encoder
        .key_header
        .as_ref()
        .is_some_and(|header| header.prefix.allow_screen_content_tools);
    let extra = if first_group || allow_screen_content {
        6
    } else {
        let noise = luma_noise(source, cfg.bit_depth);
        if noise < 0.5 {
            6
        } else if noise < 1.0 {
            4
        } else {
            2
        }
    };
    let max_frames = stats.len() - base;
    let frames = (7 + extra)
        .min(max_frames)
        .min((boost.score / 150) as usize)
        | 1;
    let half = if internal {
        (frames / 2).min(1)
    } else {
        frames / 2
    };
    let (mut before, mut after) = (half.min(max_before), half.min(max_after));
    if before < half {
        after = (2 * half - before).min(max_after);
    } else if after < half {
        before = (2 * half - after).min(max_before);
    }
    if max_before > 0 && max_after > 0 && before != after {
        let correlations = if before < after {
            &stats[base + 1..=center]
        } else {
            &stats[center + 1..]
        };
        let product: f64 = correlations
            .iter()
            .map(|s| s.cor_coeff.max(0.001))
            .product();
        let mean = product.powf(1.0 / correlations.len() as f64);
        let imbalance = (0.4 / (1.0 - mean).max(0.01)) as usize;
        before = before.min(after + imbalance);
        after = after.min(before + imbalance);
    }
    (before, after)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::temporal_filter::test_translation;

    #[test]
    fn good_lookahead_alt_ref_filter_windows_match_libaom() {
        let mut cfg = KeyFrameConfig::allintra_speed0(720, 720, 10, false, 1, 1, 42);
        cfg.cpu_used = 3;
        cfg.sb_size_128 = true;
        let mut encoder = LowDelayGoodEncoder::new(cfg, 30.0, true, None).unwrap();
        let mut filter = AltRefFilter::new(8);
        let mut sources = VecDeque::new();
        let mut next = 0;
        for (start, center, end, avg_q, boost, expected, distortion) in [
            (0, 4, 8, 127, 605, (2, 2), [4428, 327972]),
            (5, 3, 13, 150, 787, (2, 2), [4565, 360015]),
            (9, 3, 13, 159, 491, (0, 0), [0, 0]),
        ] {
            while next < end {
                let source = test_translation(next, true);
                let stats = filter
                    .first_pass
                    .analyze(
                        &source,
                        &encoder.cfg,
                        333333 + i64::from(next % 3 == 2),
                        None,
                    )
                    .unwrap();
                filter
                    .stats
                    .push_back(FirstpassStats::from_lookahead(stats));
                sources.push_back(source);
                next += 1;
            }
            let drop = start - sources.front().unwrap().order_hint;
            filter.stats.drain(..drop as usize);
            sources.drain(..drop as usize);
            encoder.next_display_order = start;
            encoder.avg_inter_qindex = avg_q;
            let stats = filter.correlation_stats();
            assert_eq!(
                group_boost(&encoder, &stats, center as i32 + 1, true, Some(13)).score,
                boost,
                "group at {start}"
            );
            assert_eq!(
                filter_window(&encoder, &sources, &stats, 0, center, false),
                expected,
                "group at {start}"
            );
            let (_, diff) =
                filter_reference(&encoder, &sources, &stats, 0, center, false, None).unwrap();
            assert_eq!(diff, distortion, "group at {start}");
        }
    }
}
