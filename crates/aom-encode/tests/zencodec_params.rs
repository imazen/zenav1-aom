use aom_decode::frame::{FrameDecode, decode_frame_obus};
use aom_dsp::entropy::{
    header::read_sequence_header_obu, leb128::uleb_decode, obu::read_obu_header, rb::ReadBitBuffer,
};
use aom_encode::key_frame::{EncodeConfig, KeyFrameConfig, KeyFrameError, KeyFramePlanes};
use aom_encode::params::{AV1_OBU, AomParams, StillConfig};
use aom_encode::video::{GoodVideoConfig, LookaheadGoodEncoder, LowDelayGoodEncoder};
use zencodec::encode::{
    ConflictPolicy, DecodeComplexity, Effort, EncodeJob, EncodeParams, EncodeParamsError,
    EncoderConfig, Fidelity, ResolutionAdjustment, ResolutionAxis,
};
use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};
use zencodec::{CodecErrorExt, ImageFormatRegistry, ResourceLimits};
use zencodec_testkit::{TestImage, pulse};
use zenpixels::{PixelFormat, PixelView};

#[test]
fn gray_and_bgr_use_the_native_zenpixels_path() {
    for (format, channels) in [(PixelFormat::GRAY8_SRGB, 1), (PixelFormat::BGR8_SRGB, 3)] {
        let data = (0..17 * 19 * channels)
            .map(|i| (i % 256) as u8)
            .collect::<Vec<_>>();
        let view = PixelView::new(&data, 17, 19, 17 * channels, &format).unwrap();
        let config = KeyFrameConfig::from_pixels(&view, 0).unwrap();
        let direct = aom_encode::pixels::encode_pixels(&view, &config).unwrap();
        let output = StillConfig::new()
            .with_fidelity(Fidelity::Lossless)
            .encode(view)
            .unwrap();
        assert_eq!(output.data(), direct);
    }
}

#[test]
fn lossless_rgb8_params_survive_strided_encode_and_decode() {
    let fixture = TestImage::rgb8_gradient(19, 17);
    let pixels = fixture.as_slice();
    let stride = 64;
    let mut padded = vec![255; stride * 17];
    for row in 0..17 {
        let start = row as usize * stride;
        padded[start..start + 57].copy_from_slice(pixels.row(row));
    }
    let pixels = PixelView::new(&padded, 19, 17, stride, pixels.format()).unwrap();
    let params = EncodeParams::new()
        .with_fidelity(Fidelity::Lossless)
        .with_effort(Effort::CodecSpecific(8))
        .with_custom(AomParams::new().with_sharpness(2));
    let still = StillConfig::new();
    let image = ImageCharacteristics::new(19, 17, PixelFormat::RGB8_SRGB);
    let point = still
        .try_resolve_operating_point_with(&params, &image)
        .unwrap();
    assert_eq!(point.effective_fidelity(), Some(Fidelity::Lossless));
    assert_eq!(point.effective_native_effort(), Some(8));
    assert_eq!(point.effective_decode_level(), Some(0));
    assert!(point.adjustments().is_empty());
    let out = still
        .try_with_params(&params)
        .unwrap()
        .encode(pixels)
        .unwrap();
    assert_eq!(out.format(), AV1_OBU);
    let registry = ImageFormatRegistry::from_vec(vec![AV1_OBU.definition().unwrap()]);
    assert_eq!(registry.detect(out.data()), Some(AV1_OBU));
    let decoded = decode_frame_obus(out.data()).unwrap();
    assert_eq!((decoded.width, decoded.height), (19, 17));
    assert_eq!(
        (
            decoded.color_primaries,
            decoded.transfer_characteristics,
            decoded.matrix_coefficients
        ),
        (1, 13, 0)
    );
    assert!(decoded.full_range);
    let original = fixture.as_slice();
    let samples = (0..17).flat_map(|row| original.row(row).as_chunks::<3>().0);
    for (i, sample) in samples.enumerate() {
        assert_eq!(
            [decoded.v[i], decoded.y[i], decoded.u[i]],
            sample.map(u16::from)
        );
    }
}

#[test]
fn checked_still_params_and_limits_fail_closed() {
    let still = StillConfig::new();
    assert!(matches!(
        still
            .clone()
            .try_with_params(&EncodeParams::new().with_fidelity(Fidelity::ssim2(85.0))),
        Err(EncodeParamsError::Fidelity(_))
    ));
    assert!(matches!(
        still.clone().try_with_params(
            &EncodeParams::new().with_custom(AomParams::new().with_fast_decode(true)),
        ),
        Err(EncodeParamsError::DecodeComplexity(_))
    ));
    let fixture = TestImage::rgb8_gradient(16, 16);
    for limits in [
        ResourceLimits::none().with_max_memory(50),
        ResourceLimits::none().with_max_output(1),
        ResourceLimits::none().with_max_total_pixels(255),
        ResourceLimits::none().with_max_frames(0),
    ] {
        let error = still
            .clone()
            .job()
            .with_limits(limits)
            .encode(fixture.as_slice())
            .unwrap_err();
        assert!(error.limit_exceeded().is_some(), "{error:?}");
    }
}

#[test]
fn still_resource_estimate_validates_geometry() {
    let config = StillConfig::new();
    let environment = ComputeEnvironment::default();
    let supported = ImageCharacteristics::new(16, 16, PixelFormat::GRAY8_SRGB);
    assert!(
        config
            .estimate_encode_resources(&supported, &environment)
            .peak_memory_bytes_est()
            .is_some()
    );
    let unsupported = ImageCharacteristics::new(i32::MAX as u32, 16, PixelFormat::GRAY8_SRGB);
    assert_eq!(
        config
            .estimate_encode_resources(&unsupported, &environment)
            .peak_memory_bytes_est(),
        None,
    );
}

#[test]
fn still_cancellation_preserves_each_testkit_stop_reason() {
    let fixture = TestImage::rgb8_gradient(16, 16);
    pulse::check_checkpoints(
        pulse::Limits {
            checkpoints: 512,
            trace_capacity: 128,
        },
        |pulse| {
            StillConfig::new()
                .with_fidelity(Fidelity::Lossless)
                .job()
                .with_pulse(pulse.share().unwrap())
                .encode(fixture.as_slice())
                .map(|_| ())
        },
        |error| match zencodec::find_cause::<KeyFrameError>(error) {
            Some(KeyFrameError::Cancelled(reason)) => Some(*reason),
            _ => None,
        },
        |_, _| Ok(()),
    )
    .unwrap();
}

#[test]
fn good_resolves_fast_decode_after_speed_and_sharpness() {
    let fast = EncodeParams::new().with_decode_complexity(DecodeComplexity::Fast);
    for (width, height, speed, sharpness, supported) in [
        (608, 720, 1, 0, true),
        (720, 720, 2, 0, true),
        (1080, 1920, 3, 7, true),
        (607, 720, 3, 0, false),
        (1081, 1920, 3, 0, false),
        (720, 720, 0, 0, false),
        (720, 720, 3, 3, false),
    ] {
        let cfg = GoodVideoConfig::new(width, height, 8, 42);
        let params = fast
            .clone()
            .with_effort(Effort::CodecSpecific(speed))
            .with_custom(AomParams::new().with_sharpness(sharpness));
        let result = cfg.try_resolve_operating_point(&params);
        if supported {
            let (config, point) = result.unwrap();
            assert_eq!(point.effective_decode_level(), Some(1));
            assert_eq!(point.effective_native_effort(), Some(speed));
            LookaheadGoodEncoder::new(config).unwrap();
        } else {
            assert!(matches!(
                result,
                Err(EncodeParamsError::DecodeComplexity(_))
            ));
        }
    }

    let fallback = fast
        .clone()
        .with_conflict_policy(ConflictPolicy::SnapToSupported);
    let (_, point) = GoodVideoConfig::new(607, 720, 8, 42)
        .try_resolve_operating_point(&fallback)
        .unwrap();
    assert_eq!(
        point.effective_decode_complexity(),
        DecodeComplexity::Normal
    );
    assert!(matches!(
        point.adjustments(),
        [ResolutionAdjustment::Snapped {
            axis: ResolutionAxis::DecodeComplexity,
            ..
        }]
    ));

    let cfg = GoodVideoConfig::new(720, 720, 8, 42);
    let conflict = fast.with_custom(AomParams::new().with_fast_decode(false));
    assert!(matches!(
        cfg.try_with_params(&conflict),
        Err(EncodeParamsError::Custom(_))
    ));
    for (policy, level) in [
        (ConflictPolicy::PreferCustom, 0),
        (ConflictPolicy::PreferStandard, 1),
    ] {
        let (_, point) = cfg
            .try_resolve_operating_point(&conflict.clone().with_conflict_policy(policy))
            .unwrap();
        assert_eq!(point.effective_decode_level(), Some(level));
        assert_eq!(point.adjustments().len(), 1);
    }
}

#[test]
fn good_params_encode_the_same_bytes_as_the_native_settings() {
    let (width, height) = (608, 720);
    let mut y = vec![0u16; width * height];
    let chroma = vec![128u16; width * height / 4];
    let direct = GoodVideoConfig::new(width, height, 8, 41)
        .with_speed(3)
        .with_fast_decode(true);
    let params = EncodeParams::new()
        .with_fidelity(Fidelity::codec_quality(41.0))
        .with_effort(Effort::CodecSpecific(3))
        .with_decode_complexity(DecodeComplexity::Fast);
    let adapted = GoodVideoConfig::new(width, height, 8, 55)
        .with_speed(1)
        .try_with_params(&params)
        .unwrap();
    let mut direct = LowDelayGoodEncoder::new(direct).unwrap();
    let mut adapted = LowDelayGoodEncoder::new(adapted).unwrap();
    for offset in [0, 5] {
        for (i, sample) in y.iter_mut().enumerate() {
            *sample = (((i % width + offset) / 3 + i / width / 5) % 256) as u16;
        }
        let planes = KeyFramePlanes::new(&y, &chroma, &chroma);
        let opts = EncodeConfig::new();
        assert_eq!(
            direct.encode(planes, &opts).unwrap(),
            adapted.encode(planes, &opts).unwrap()
        );
    }
}

fn sequence_filters(mut obus: &[u8]) -> (bool, bool) {
    while !obus.is_empty() {
        let header = read_obu_header(obus).unwrap();
        assert!(header.obu_has_size_field);
        let (size, size_bytes) = uleb_decode(&obus[header.header_len..]).unwrap();
        let start = header.header_len + size_bytes;
        let (payload, remaining) = obus[start..].split_at(size as usize);
        if header.obu_type == 1 {
            let sequence = read_sequence_header_obu(&mut ReadBitBuffer::new(payload)).seq_header;
            return (sequence.enable_restoration, sequence.enable_cdef);
        }
        obus = remaining;
    }
    panic!("stream has no sequence header");
}

fn decode_with_oracle(obus: &[u8], width: usize, height: usize) -> FrameDecode {
    let frame = decode_frame_obus(obus).unwrap();
    assert_eq!((frame.width, frame.height), (width, height));
    let oracle = aom_sys_ref::ref_decode_av1_kf(obus, width, height);
    assert_eq!(frame.y, oracle.y);
    assert_eq!(frame.u, oracle.u);
    assert_eq!(frame.v, oracle.v);
    frame
}

#[test]
fn still_decode_profiles_signal_the_requested_av1_filters() {
    let (width, height) = (96, 96);
    let pixels: Vec<u8> = (0..width * height)
        .map(|i| ((i / width + i % width) * 3 + (i * 37 % 9)) as u8)
        .collect();
    let format = PixelFormat::GRAY8_SRGB;
    let view = PixelView::new(&pixels, width, height, width as usize, &format).unwrap();
    let image = ImageCharacteristics::new(width, height, PixelFormat::GRAY8_SRGB);
    let still = StillConfig::new()
        .with_cdef(true)
        .with_loop_restoration(true);
    let mut cdef_headers = Vec::new();
    for (tier, level, filters) in [
        (DecodeComplexity::Normal, 0, (true, true)),
        (DecodeComplexity::Fast, 1, (false, true)),
        (DecodeComplexity::Fastest, 2, (false, false)),
    ] {
        assert_eq!(
            still
                .supported_decode_complexities()
                .iter()
                .find(|option| option.matches(tier))
                .unwrap()
                .native_level(),
            Some(level)
        );
        let params = EncodeParams::new().with_decode_complexity(tier);
        let point = still
            .try_resolve_operating_point_with(&params, &image)
            .unwrap();
        assert_eq!(point.effective_decode_complexity(), tier);
        assert_eq!(point.effective_decode_level(), Some(level));
        assert!(point.adjustments().is_empty());

        let configured = still.clone().try_with_params(&params).unwrap();
        assert_eq!(configured.decode_complexity(), Some(tier));
        assert_eq!(
            configured
                .try_resolve_operating_point(&image)
                .unwrap()
                .effective_decode_level(),
            Some(level)
        );
        let output = configured.encode(view.clone()).unwrap();
        let direct = still
            .clone()
            .try_with_decode_complexity(tier)
            .unwrap()
            .encode(view.clone())
            .unwrap();
        assert_eq!(output.data(), direct.data());

        let mut native = KeyFrameConfig::from_pixels(&view, 30).unwrap();
        native.enable_cdef = true;
        native.enable_restoration = true;
        let (native, native_point) = native.try_resolve_operating_point(&params).unwrap();
        assert_eq!(native_point.effective_decode_level(), Some(level));
        assert_eq!((native.enable_restoration, native.enable_cdef), filters,);
        assert_eq!(
            output.data(),
            aom_encode::pixels::encode_pixels(&view, &native).unwrap(),
        );
        assert_eq!(sequence_filters(output.data()), filters);

        let decoded = decode_with_oracle(output.data(), width as usize, height as usize);
        if !filters.0 {
            assert_eq!(decoded.lr_frame_restoration_type, [0; 3]);
        }
        cdef_headers.push((decoded.cdef_bits, decoded.cdef_strengths));
    }
    assert_eq!(cdef_headers[2], (0, [0; 8]));
    assert_ne!(cdef_headers[1], cdef_headers[2]);
}

#[test]
fn native_decode_profile_survives_reresolution_and_restores_configured_filters() {
    use DecodeComplexity::{Fast, Fastest, Normal};

    let (width, height) = (32, 32);
    let pixels: Vec<u8> = (0..width * height).map(|i| (i * 37) as u8).collect();
    let format = PixelFormat::GRAY8_SRGB;
    let view = PixelView::new(&pixels, width, height, width as usize, &format).unwrap();

    for baseline in [(true, true), (true, false), (false, true), (false, false)] {
        let mut config = KeyFrameConfig::from_pixels(&view, 30).unwrap();
        (config.enable_restoration, config.enable_cdef) = baseline;

        for (requested, expected, level, filters) in [
            (Some(Fastest), Fastest, 2, (false, false)),
            (None, Fastest, 2, (false, false)),
            (Some(Normal), Normal, 0, baseline),
            (Some(Fastest), Fastest, 2, (false, false)),
            (Some(Fast), Fast, 1, (false, baseline.1)),
            (Some(Normal), Normal, 0, baseline),
        ] {
            let mut params = EncodeParams::new();
            if let Some(tier) = requested {
                params = params.with_decode_complexity(tier);
            }
            let (resolved, point) = config.try_resolve_operating_point(&params).unwrap();
            assert_eq!(point.requested_decode_complexity(), requested);
            assert_eq!(point.effective_decode_complexity(), expected);
            assert_eq!(point.effective_decode_level(), Some(level));
            assert_eq!((resolved.enable_restoration, resolved.enable_cdef), filters);

            let obus = aom_encode::pixels::encode_pixels(&view, &resolved).unwrap();
            assert_eq!(sequence_filters(&obus), filters);
            decode_with_oracle(&obus, width as usize, height as usize);
            config = resolved;
        }
    }
}

#[test]
fn good_fastest_disables_both_filters_outside_native_tuning_range() {
    let (width, height) = (64, 64);
    let y: Vec<u16> = (0..width * height)
        .map(|i| ((i / width + i % width) * 3 % 256) as u16)
        .collect();
    let chroma = vec![128; width * height / 4];
    let planes = KeyFramePlanes::new(&y, &chroma, &chroma);
    let config = GoodVideoConfig::new(width, height, 8, 42);
    let request = EncodeParams::new().with_decode_complexity(DecodeComplexity::Fastest);
    let (configured, point) = config.try_resolve_operating_point(&request).unwrap();
    assert_eq!(
        point.effective_decode_complexity(),
        DecodeComplexity::Fastest
    );
    assert_eq!(point.effective_decode_level(), Some(2));
    assert!(point.adjustments().is_empty());

    let default = LowDelayGoodEncoder::new(config)
        .unwrap()
        .encode(planes, &EncodeConfig::new())
        .unwrap();
    let fastest = LowDelayGoodEncoder::new(configured)
        .unwrap()
        .encode(planes, &EncodeConfig::new())
        .unwrap();
    assert_eq!(sequence_filters(&default), (true, true));
    assert_eq!(sequence_filters(&fastest), (false, false));
    let decoded = decode_with_oracle(&fastest, width, height);
    assert_eq!(decoded.lr_frame_restoration_type, [0; 3]);
    assert_eq!(decoded.cdef_strengths, [0; 8]);
    assert_eq!(decoded.cdef_uv_strengths, [0; 8]);
    assert_eq!(decoded.cdef_bits, 0);
}
