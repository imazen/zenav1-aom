use aom_encode::key_frame::{
    EncodeConfig, EncodeLimits, KeyFrameConfig, KeyFrameError, KeyFramePlanes, encode_key_frame,
    encode_key_frame_with,
};
use aom_encode::video::{GoodVideoConfig, LookaheadGoodEncoder, LowDelayGoodEncoder};

fn pad_rows(samples: &[u16], width: usize, stride: usize) -> Vec<u16> {
    let rows = samples.len() / width;
    let mut padded = vec![u16::MAX; (rows - 1) * stride + width];
    for (source, destination) in samples.chunks_exact(width).zip(padded.chunks_mut(stride)) {
        destination[..width].copy_from_slice(source);
    }
    padded
}

#[test]
fn strided_superres_matches_tight_and_validates_the_last_row() {
    let (width, height) = (48, 32);
    let y = (0..width * height)
        .map(|i| ((i * 13) & 255) as u16)
        .collect::<Vec<_>>();
    let stride = width + 7;
    let padded = pad_rows(&y, width, stride);
    let mut config = KeyFrameConfig::allintra_speed0(width, height, 8, true, 1, 1, 35);
    config.superres_denom = 10;
    let tight = encode_key_frame(KeyFramePlanes::new(&y, &[], &[]), &config).unwrap();
    let strided = KeyFramePlanes::new(&padded, &[], &[]).with_strides([stride, 0, 0]);
    let encoded = encode_key_frame(strided, &config).unwrap();
    assert_eq!(encoded, tight);
    let oracle = aom_sys_ref::ref_decode_av1_kf(&encoded, width, height);
    assert_eq!(
        aom_decode::frame::decode_frame_obus(&encoded).unwrap().y,
        oracle.y
    );
    assert!(matches!(
        encode_key_frame(strided.with_strides([width - 1, 0, 0]), &config),
        Err(KeyFrameError::PlaneStride { plane: 0, .. })
    ));
    let short =
        KeyFramePlanes::new(&padded[..padded.len() - 1], &[], &[]).with_strides([stride, 0, 0]);
    assert!(matches!(
        encode_key_frame(short, &config),
        Err(KeyFrameError::PlaneSize { plane: 0, .. })
    ));
    let limits = EncodeLimits::new().with_max_memory_bytes(config.estimate().peak_memory_bytes);
    let opts = EncodeConfig::new().with_limits(limits);
    assert!(matches!(
        encode_key_frame_with(strided, &config, &opts),
        Err(KeyFrameError::LimitExceeded {
            what: "memory_bytes",
            ..
        })
    ));
    let mut invalid = padded.clone();
    invalid[stride] = 256;
    let invalid = KeyFramePlanes::new(&invalid, &[], &[]).with_strides([stride, 0, 0]);
    assert!(matches!(
        encode_key_frame(invalid, &config),
        Err(KeyFrameError::SampleRange { plane: 0, .. })
    ));
}

#[test]
fn both_good_encoders_match_tight_chroma_and_luma() {
    let (width, height) = (40, 32);
    let (chroma_width, chroma_height) = (20, 16);
    let u = vec![109u16; chroma_width * chroma_height];
    let v = vec![151u16; chroma_width * chroma_height];
    let strides = [49, 24, 27];
    let padded_u = pad_rows(&u, chroma_width, strides[1]);
    let padded_v = pad_rows(&v, chroma_width, strides[2]);

    let cfg = GoodVideoConfig::new(width, height, 8, 36);
    let mut low_delay = LowDelayGoodEncoder::new(cfg).unwrap();
    let mut low_delay_strided = LowDelayGoodEncoder::new(cfg).unwrap();
    let mut lookahead = LookaheadGoodEncoder::new(cfg).unwrap();
    let mut lookahead_strided = LookaheadGoodEncoder::new(cfg).unwrap();
    let opts = EncodeConfig::new();
    let mut stream = Vec::new();
    for offset in [0, 3] {
        let y = (0..width * height)
            .map(|i| ((i * 13 + offset) & 255) as u16)
            .collect::<Vec<_>>();
        let padded_y = pad_rows(&y, width, strides[0]);
        let tight = KeyFramePlanes::new(&y, &u, &v);
        let strided = KeyFramePlanes::new(&padded_y, &padded_u, &padded_v).with_strides(strides);
        let encoded = low_delay_strided.encode(strided, &opts).unwrap();
        assert_eq!(low_delay.encode(tight, &opts).unwrap(), encoded);
        stream.extend_from_slice(&encoded);
        assert_eq!(
            lookahead.encode(tight, &opts).unwrap(),
            lookahead_strided.encode(strided, &opts).unwrap()
        );
    }
    assert_eq!(
        lookahead.finish(&opts).unwrap(),
        lookahead_strided.finish(&opts).unwrap()
    );
    let decoded = aom_sys_ref::ref_decode_av1_stream_frame(&stream, 1, width, height);
    assert_eq!(decoded.y.len(), width * height);
    assert_eq!(decoded.u.len(), chroma_width * chroma_height);
}

fn sample(x: usize, y: usize, c: usize, depth: u8) -> u16 {
    let max = (1u32 << depth) - 1;
    (((x * 3 + y * 5 + (x * y) / 7 + c * 37) % 200 + 20) as u32 * max / 255) as u16
}

fn make_plane(w: usize, h: usize, c: usize, depth: u8) -> Vec<u16> {
    (0..w * h).map(|i| sample(i % w, i / w, c, depth)).collect()
}

fn assert_allintra_strided_matches_tight(cfg: &KeyFrameConfig, label: &str) {
    let (w, h, d) = (cfg.width, cfg.height, cfg.bit_depth);
    let (cw, ch) = cfg.chroma_dims();
    let y = make_plane(w, h, 0, d);
    let (u, v) = if cfg.monochrome {
        (Vec::new(), Vec::new())
    } else {
        (make_plane(cw, ch, 1, d), make_plane(cw, ch, 2, d))
    };

    let tight_planes = KeyFramePlanes::new(&y, &u, &v);
    assert_eq!(tight_planes.strides(), None);
    let tight = encode_key_frame(tight_planes, cfg).expect(label);

    let strides = [w + 7, cw + 3, cw + 11];
    let py = pad_rows(&y, w, strides[0]);
    let (pu, pv) = if cfg.monochrome {
        (Vec::new(), Vec::new())
    } else {
        (pad_rows(&u, cw, strides[1]), pad_rows(&v, cw, strides[2]))
    };
    let strided_planes = KeyFramePlanes::new(&py, &pu, &pv).with_strides(strides);
    assert_eq!(strided_planes.strides(), Some(strides));
    let strided = encode_key_frame(strided_planes, cfg).expect(label);

    assert!(!tight.is_empty(), "{label}");
    assert_eq!(tight, strided, "{label}: strided stream differs from tight");
}

fn allintra_fast(
    w: usize,
    h: usize,
    depth: u8,
    mono: bool,
    ss_x: usize,
    ss_y: usize,
) -> KeyFrameConfig {
    let mut cfg = KeyFrameConfig::allintra_speed0(w, h, depth, mono, ss_x, ss_y, 32);
    cfg.cpu_used = 9;
    cfg
}

#[test]
fn strided_allintra_matches_tight_across_subsampling_depths_and_odd_sizes() {
    for (w, h) in [(64, 64), (65, 67), (33, 27)] {
        for depth in [8, 10, 12] {
            for (ss_name, ss_x, ss_y) in [("420", 1, 1), ("422", 1, 0), ("444", 0, 0)] {
                let cfg = allintra_fast(w, h, depth, false, ss_x, ss_y);
                assert_allintra_strided_matches_tight(
                    &cfg,
                    &format!("{w}x{h} bd{depth} {ss_name}"),
                );
            }
            let mono = allintra_fast(w, h, depth, true, 1, 1);
            assert_allintra_strided_matches_tight(&mono, &format!("{w}x{h} bd{depth} mono"));
        }
    }
}

#[test]
fn strided_superres_odd_sizes_match_tight() {
    for denom in [9u8, 16] {
        let mut cfg = allintra_fast(65, 67, 8, false, 1, 1);
        cfg.superres_denom = denom;
        cfg.enable_cdef = false;
        cfg.enable_restoration = false;
        assert_allintra_strided_matches_tight(&cfg, &format!("65x67 superres denom={denom}"));
    }
}

#[test]
fn strided_superres_speed0_non_8_aligned_matches_tight_and_decodes() {
    for (w, h) in [(64usize, 63usize), (63, 63)] {
        let mut cfg = KeyFrameConfig::allintra_speed0(w, h, 8, false, 1, 1, 35);
        cfg.superres_denom = 10;
        cfg.enable_cdef = false;
        cfg.enable_restoration = false;

        let (cw, ch) = cfg.chroma_dims();
        let y = make_plane(w, h, 0, 8);
        let u = make_plane(cw, ch, 1, 8);
        let v = make_plane(cw, ch, 2, 8);

        let tight = encode_key_frame(KeyFramePlanes::new(&y, &u, &v), &cfg).unwrap();
        let strides = [w + 7, cw + 3, cw + 5];
        let py = pad_rows(&y, w, strides[0]);
        let pu = pad_rows(&u, cw, strides[1]);
        let pv = pad_rows(&v, cw, strides[2]);
        let strided = encode_key_frame(
            KeyFramePlanes::new(&py, &pu, &pv).with_strides(strides),
            &cfg,
        )
        .unwrap();
        assert_eq!(tight, strided, "{w}x{h} speed0 superres mismatch");

        let oracle = aom_sys_ref::ref_decode_av1_kf(&tight, w, h);
        let decoded = aom_decode::frame::decode_frame_obus(&tight).unwrap();
        assert_eq!(
            decoded.y, oracle.y,
            "{w}x{h} speed0 superres decode mismatch"
        );
    }
}

#[test]
fn monochrome_ignores_chroma_slices_and_strides() {
    let cfg = allintra_fast(33, 27, 8, true, 1, 1);
    let y = make_plane(33, 27, 0, 8);
    let bad_chroma = [0xFFFFu16; 16];

    let tight_clean = encode_key_frame(KeyFramePlanes::new(&y, &[], &[]), &cfg).unwrap();
    let tight_dirty =
        encode_key_frame(KeyFramePlanes::new(&y, &bad_chroma, &bad_chroma), &cfg).unwrap();
    assert_eq!(tight_clean, tight_dirty);

    let ys = 33 + 5;
    let py = pad_rows(&y, 33, ys);
    let strided = encode_key_frame(
        KeyFramePlanes::new(&py, &bad_chroma, &bad_chroma).with_strides([ys, 99, 123]),
        &cfg,
    )
    .unwrap();
    assert_eq!(tight_clean, strided);
}

#[test]
fn strided_geometry_and_sample_range_refusals() {
    let (w, h) = (33usize, 27usize);
    let cfg = allintra_fast(w, h, 8, false, 1, 1);
    let (cw, ch) = cfg.chroma_dims();
    let (ys, us, vs) = (w + 7, cw + 3, cw + 11);
    let y = pad_rows(&make_plane(w, h, 0, 8), w, ys);
    let u = pad_rows(&make_plane(cw, ch, 1, 8), cw, us);
    let v = pad_rows(&make_plane(cw, ch, 2, 8), cw, vs);

    for (idx, strides) in [[w - 1, us, vs], [ys, cw - 1, vs], [ys, us, cw - 1]]
        .into_iter()
        .enumerate()
    {
        let err = encode_key_frame(KeyFramePlanes::new(&y, &u, &v).with_strides(strides), &cfg)
            .unwrap_err();
        assert!(
            matches!(err, KeyFrameError::PlaneStride { plane, .. } if plane == idx),
            "expected PlaneStride on plane {idx}, got {err:?}"
        );
    }

    for (idx, planes) in [
        KeyFramePlanes::new(&y[..y.len() - 1], &u, &v).with_strides([ys, us, vs]),
        KeyFramePlanes::new(&y, &u[..u.len() - 1], &v).with_strides([ys, us, vs]),
        KeyFramePlanes::new(&y, &u, &v[..v.len() - 1]).with_strides([ys, us, vs]),
        KeyFramePlanes::new(&y, &u, &v).with_strides([usize::MAX, us, vs]),
        KeyFramePlanes::new(&y, &u, &v).with_strides([ys, usize::MAX, vs]),
        KeyFramePlanes::new(&y, &u, &v).with_strides([ys, us, usize::MAX]),
    ]
    .into_iter()
    .enumerate()
    {
        let err = encode_key_frame(planes, &cfg).unwrap_err();
        assert!(
            matches!(err, KeyFrameError::PlaneSize { plane, .. } if plane == idx % 3),
            "expected PlaneSize on plane {}, got {err:?}",
            idx % 3
        );
    }

    for idx in 0..3 {
        let (mut by, mut bu, mut bv) = (y.clone(), u.clone(), v.clone());
        match idx {
            0 => by[ys + 1] = 300,
            1 => bu[us + 1] = 300,
            _ => bv[vs + 1] = 300,
        }
        let err = encode_key_frame(
            KeyFramePlanes::new(&by, &bu, &bv).with_strides([ys, us, vs]),
            &cfg,
        )
        .unwrap_err();
        assert!(
            matches!(err, KeyFrameError::SampleRange { plane, got: 300, .. } if plane == idx),
            "expected SampleRange on plane {idx}, got {err:?}"
        );
    }

    // Tight strides passed explicitly allow trailing slack (never read), while tight `new` still
    // rejects a short buffer.
    let (ty, tu, tv) = (
        make_plane(w, h, 0, 8),
        make_plane(cw, ch, 1, 8),
        make_plane(cw, ch, 2, 8),
    );
    assert!(matches!(
        encode_key_frame(KeyFramePlanes::new(&ty[..ty.len() - 1], &tu, &tv), &cfg),
        Err(KeyFrameError::PlaneSize { plane: 0, .. })
    ));
    let mut long = ty.clone();
    long.push(0xFFFF);
    let tight = encode_key_frame(KeyFramePlanes::new(&ty, &tu, &tv), &cfg).unwrap();
    let with_slack = encode_key_frame(
        KeyFramePlanes::new(&long, &tu, &tv).with_strides([w, cw, cw]),
        &cfg,
    )
    .unwrap();
    assert_eq!(tight, with_slack);
}
