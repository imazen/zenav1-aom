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
