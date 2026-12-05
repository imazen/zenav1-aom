use aom_encode::low_complexity_decode::LowComplexityDecode;
use aom_encode::rd::{EncMode, FrameUpdateType};
use aom_encode::ref_gop::FrameType;
use aom_sys_ref::ref_low_complexity_decode_speed_features;

#[test]
fn low_complexity_decode_configuration_gate() {
    let resolve = LowComplexityDecode::for_encoder;
    assert!(resolve(false, EncMode::Good, 1, 720, 1280, 0).is_none());
    assert!(resolve(true, EncMode::Allintra, 1, 720, 1280, 0).is_none());
    assert!(resolve(true, EncMode::Realtime, 1, 720, 1280, 0).is_none());
    assert!(resolve(true, EncMode::Good, 0, 720, 1280, 0).is_none());
    assert!(resolve(true, EncMode::Good, 4, 720, 1280, 0).is_none());
    assert!(resolve(true, EncMode::Good, 1, 607, 1280, 0).is_none());
    assert!(resolve(true, EncMode::Good, 1, 1920, 1081, 0).is_none());
    assert!(resolve(true, EncMode::Good, 1, 720, 1280, 3).is_none());
    assert!(resolve(true, EncMode::Good, 1, 608, 1280, 2).is_some());
    assert!(resolve(true, EncMode::Good, 3, 1920, 1080, 4).is_some());
}

#[test]
fn resolved_low_complexity_decode_overrides_match_libaom() {
    let frames = [
        (FrameType::Key, FrameUpdateType::Kf),
        (FrameType::IntraOnly, FrameUpdateType::Lf),
        (FrameType::Inter, FrameUpdateType::Lf),
        (FrameType::Inter, FrameUpdateType::Gf),
        (FrameType::Inter, FrameUpdateType::Arf),
        (FrameType::Inter, FrameUpdateType::Overlay),
        (FrameType::Inter, FrameUpdateType::IntnlOverlay),
        (FrameType::Inter, FrameUpdateType::IntnlArf),
    ];
    let sizes = [
        (607, 1280),
        (608, 1280),
        (1280, 719),
        (1280, 720),
        (720, 720),
        (1080, 1920),
        (1920, 1080),
        (1081, 1920),
    ];
    for speed in 1..=3 {
        let mode = LowComplexityDecode::for_encoder(true, EncMode::Good, speed, 1280, 720, 0)
            .expect("720p GOOD mode must support low-complexity decode");
        for (width, height) in sizes {
            for (frame, update) in frames {
                for level in [1, 2] {
                    let with_c_flag = |enabled| {
                        ref_low_complexity_decode_speed_features(
                            speed,
                            (width, height),
                            frame as i32,
                            update as i32,
                            i32::from(level),
                            enabled,
                        )
                    };
                    let (mut levels, mut biases) = with_c_flag(false);
                    let p = mode.for_frame(width as usize, height as usize, frame, update, level);
                    levels[0] = i32::from(p.use_more_sharp_interp);
                    levels[1] = i32::from(p.adaptive_luma_filter_skip);
                    levels[2] = i32::from(p.weighted_chroma_distortion);
                    if let Some(hd) = p.hd {
                        levels[3] |= i32::from(hd.disable_global_motion_search);
                        levels[4] = hd.global_motion_error_advantage_level;
                        levels[5] = hd.reference_frame_mvs_level;
                        levels[6] = hd.adaptive_cdef_mode;
                        levels[7] = hd.dual_sgr_penalty_level;
                        levels[8] = hd.switchable_restoration_bias_level.unwrap_or(levels[8]);
                        levels[9] = i32::from(hd.skip_loop_filter_using_error);
                        levels[10] = hd.split_partition_penalty_level as i32;
                        if let Some(size) = hd.restoration_unit_size {
                            levels[11] = size;
                            levels[12] = size;
                        }
                        biases = hd.motion_mode_bias_pct;
                    }
                    assert_eq!(
                        (levels, biases),
                        with_c_flag(true),
                        "speed {speed}, {width}x{height}, {frame:?}/{update:?}, pyramid level {level}"
                    );
                }
            }
        }
    }
}

#[test]
fn split_penalty_preserves_raw_cost_when_off_or_at_128x128() {
    use aom_encode::low_complexity_decode::SplitPartitionPenalty::{Mild, Off, Strong};

    let raw = (1_u64 << 53) as i64 + 1;
    assert_eq!(Off.comparison_cost(3, raw), raw);
    assert_eq!(Strong.comparison_cost(15, 10_000), 10_000);
    assert_eq!(Strong.comparison_cost(3, 10_000), 11_000);
    assert_eq!(Mild.comparison_cost(12, 10_000), 10_100);
}
