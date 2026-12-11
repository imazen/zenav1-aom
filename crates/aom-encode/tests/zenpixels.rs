use aom_decode::frame::decode_frame_obus;
use aom_encode::key_frame::{
    EncodeConfig, EncodeLimits, KeyFrameConfig, KeyFrameError, KeyFramePlanes, encode_key_frame,
};
use aom_encode::pixels::{encode_pixels, encode_planar, encode_planar_with};
use aom_encode::video::{GoodVideoConfig, LookaheadGoodEncoder, LowDelayGoodEncoder};
use zenpixels::{
    BandSizing, BitPacking, ChromaSiting, Cicp, MatrixCoefficients, Orientation, PixelBuf,
    PixelFormat, PixelRect, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride,
    SampleType, SignalRange, formats,
};

fn format(role: PlaneRole, packing: BitPacking, divisors: (u8, u8)) -> PlaneFormat {
    PlaneFormat::new(role, SampleType::U16)
        .with_subsampling(divisors.0, divisors.1)
        .try_with_packing(packing)
        .unwrap()
}

fn padded_codes(samples: &[u16], width: usize, stride: usize, padding: u16) -> Vec<u16> {
    let mut result = vec![padding; stride * (samples.len() / width)];
    for (src, dest) in samples
        .chunks_exact(width)
        .zip(result.chunks_exact_mut(stride))
    {
        dest[..width].copy_from_slice(src);
    }
    result
}

#[test]
fn padded_yuv_and_p010_encode_the_same_codes() {
    let (w, h) = (33u32, 19u32);
    let (cw, ch) = (17u32, 10u32);
    let y = (0..w * h)
        .map(|i| 64 + (i * 19 % 850) as u16)
        .collect::<Vec<_>>();
    let u = (0..cw * ch)
        .map(|i| 384 + (i * 13 % 250) as u16)
        .collect::<Vec<_>>();
    let v = (0..cw * ch)
        .map(|i| 384 + (i * 7 % 250) as u16)
        .collect::<Vec<_>>();
    let y_pad = padded_codes(&y, 33, 39, u16::MAX);
    let u_pad = padded_codes(&u, 17, 23, u16::MAX);
    let v_pad = padded_codes(&v, 17, 21, u16::MAX);
    let lsb = BitPacking::U10_LSB;
    let y_view = PlaneView::from_samples_strided(
        &y_pad,
        w,
        h,
        SampleStride::new(39),
        format(PlaneRole::Y, lsb, (1, 1)),
    )
    .unwrap();
    let u_view = PlaneView::from_samples_strided(
        &u_pad,
        cw,
        ch,
        SampleStride::new(23),
        format(PlaneRole::Cb, lsb, (2, 2)),
    )
    .unwrap();
    let v_view = PlaneView::from_samples_strided(
        &v_pad,
        cw,
        ch,
        SampleStride::new(21),
        format(PlaneRole::Cr, lsb, (2, 2)),
    )
    .unwrap();
    let color = Cicp::new(1, 1, 1, false);
    fn tag(view: PlanarView<'_>) -> PlanarView<'_> {
        view.with_matrix_coefficients(MatrixCoefficients::BT709)
            .with_chroma_siting(ChromaSiting::TopLeft)
            .with_range_override(SignalRange::Narrow)
    }
    // The caller can supply a raw CICP tuple when the view describes only matrix and range.
    let view = tag(PlanarView::new(w, h, &[v_view, y_view, u_view]).unwrap());
    let mut cfg = KeyFrameConfig::from_planar(&view, 0).unwrap();
    cfg.color =
        aom_encode::key_frame::ColorDescription::from_cicp(color, ChromaSiting::TopLeft).unwrap();
    let obu = encode_planar(&view, &cfg).unwrap();
    assert_eq!(
        obu,
        encode_key_frame(KeyFramePlanes::new(&y, &u, &v), &cfg).unwrap()
    );

    let p010_y = y.iter().map(|&code| (code << 6) | 0x3f).collect::<Vec<_>>();
    let p010_uv = u
        .iter()
        .zip(&v)
        .flat_map(|(&u, &v)| [(u << 6) | 0x3f, v << 6])
        .collect::<Vec<_>>();
    let p010_y = PlaneView::from_samples(
        &p010_y,
        w,
        h,
        format(PlaneRole::Y, BitPacking::P010, (1, 1)),
    )
    .unwrap();
    let p010_uv = PlaneView::from_samples(
        &p010_uv,
        cw,
        ch,
        format(PlaneRole::CbCr, BitPacking::P010, (2, 2)),
    )
    .unwrap();
    let p010 = tag(PlanarView::new(w, h, &[p010_y, p010_uv]).unwrap());
    assert_eq!(obu, encode_planar(&p010, &cfg).unwrap());
    let exceed = encode_planar_with(
        &p010,
        &cfg,
        &EncodeConfig::new().with_limits(
            EncodeLimits::new().with_max_memory_bytes(cfg.estimate().peak_memory_bytes),
        ),
    )
    .unwrap_err();
    assert!(matches!(
        exceed.error(),
        KeyFrameError::LimitExceeded {
            what: "memory_bytes",
            ..
        }
    ));

    let off_phase = view.crop(PixelRect::new(1, 0, w - 1, h)).unwrap();
    assert!(KeyFrameConfig::from_planar(&off_phase, 0).is_err());

    let rust = decode_frame_obus(&obu).unwrap();
    let oracle = aom_sys_ref::ref_decode_av1_kf(&obu, w as usize, h as usize);
    assert_eq!((&rust.y, &rust.u, &rust.v), (&y, &u, &v));
    assert_eq!((&oracle.y, &oracle.u, &oracle.v), (&y, &u, &v));
    assert_eq!(rust.cicp().unwrap(), color);
    let decoded = rust.planar_view().unwrap();
    assert_eq!(decoded.chroma_siting(), ChromaSiting::TopLeft);
    assert_eq!(decoded.effective_range(), Some(SignalRange::Narrow));
    let borrowed = decoded.plane_by_role(PlaneRole::Cb).unwrap();
    assert_eq!(
        borrowed.as_strided().unwrap().0.as_ptr(),
        rust.u.as_ptr().cast()
    );
    assert_eq!(
        borrowed.as_code_plane(0).unwrap().encoding().code_bits(),
        10
    );
    assert_eq!(obu, encode_planar(&decoded, &cfg).unwrap());
}

#[test]
fn packed_rgb_and_bgr_use_identity_without_a_color_transform() {
    let (w, h, stride) = (19u32, 17u32, 64usize);
    let mut rgb = vec![255u8; stride * h as usize];
    let mut bgr = rgb.clone();
    let mut y = Vec::new();
    let mut u = Vec::new();
    let mut v = Vec::new();
    for row in 0..h as usize {
        for x in 0..w as usize {
            let (r, g, b) = ((x * 7) as u8, (row * 9) as u8, ((row + x) * 5) as u8);
            let pos = row * stride + 3 * x;
            rgb[pos..pos + 3].copy_from_slice(&[r, g, b]);
            bgr[pos..pos + 3].copy_from_slice(&[b, g, r]);
            y.push(u16::from(g));
            u.push(u16::from(b));
            v.push(u16::from(r));
        }
    }
    let rgb = PixelView::new(&rgb, w, h, stride, &formats::RGB8_SRGB).unwrap();
    let bgr = PixelView::new(&bgr, w, h, stride, &formats::BGR8_SRGB).unwrap();
    let config = KeyFrameConfig::from_pixels(&rgb, 0).unwrap();
    let obu = encode_pixels(&rgb, &config).unwrap();
    assert_eq!(obu, encode_pixels(&bgr, &config).unwrap());
    let mut banded =
        PixelBuf::new_banded(w, h, PixelFormat::RGB8_SRGB, BandSizing::RowsPerBand(5)).unwrap();
    for y_row in 0..h {
        banded.row_mut(y_row).copy_from_slice(rgb.row(y_row));
    }
    let banded_view = banded.as_view();
    assert!(banded_view.as_strided().is_none());
    assert_eq!(obu, encode_pixels(&banded_view, &config).unwrap());
    assert!(
        encode_pixels(
            &rgb.clone().with_orientation(Orientation::Rotate90),
            &config
        )
        .is_err()
    );
    let oracle = aom_sys_ref::ref_decode_av1_kf(&obu, w as usize, h as usize);
    let decoded = decode_frame_obus(&obu).unwrap();
    assert_eq!((&oracle.y, &oracle.u, &oracle.v), (&y, &u, &v));
    assert_eq!((&decoded.y, &decoded.u, &decoded.v), (&y, &u, &v));
    assert_eq!(decoded.cicp().unwrap(), Cicp::new(1, 13, 0, true));
    let planar = decoded.planar_view().unwrap();
    assert!(planar.plane_by_role(PlaneRole::Y).is_none());
    assert_eq!(
        planar
            .plane_by_role(PlaneRole::R)
            .unwrap()
            .as_strided()
            .unwrap()
            .0
            .as_ptr(),
        decoded.v.as_ptr().cast()
    );
}

#[test]
fn packed_gray_uses_one_plane() {
    let samples = (0..19 * 17).map(|v| (v % 256) as u8).collect::<Vec<_>>();
    let view = PixelView::new(&samples, 19, 17, 19, &formats::GRAY8_SRGB).unwrap();
    let config = KeyFrameConfig::from_pixels(&view, 0).unwrap();
    let obu = encode_pixels(&view, &config).unwrap();
    let oracle = aom_sys_ref::ref_decode_av1_kf(&obu, 19, 17);
    let decoded = decode_frame_obus(&obu).unwrap();
    let expected: Vec<_> = samples.into_iter().map(u16::from).collect();
    assert_eq!(oracle.y, expected);
    assert_eq!(decoded.y, expected);
    assert_eq!(decoded.planar_view().unwrap().planes().len(), 1);
}

#[test]
fn good_encoders_accept_padded_planar_frames() {
    let (w, h) = (40u32, 32u32);
    let frames = [0, 3].map(|offset| {
        (0..w * h)
            .map(|i| ((i * 13 + offset) & 255) as u16)
            .collect::<Vec<_>>()
    });
    let padded = frames
        .each_ref()
        .map(|frame| padded_codes(frame, w as usize, 49, u16::MAX));
    let packing = BitPacking::lsb(8).unwrap();
    let views = padded.each_ref().map(|samples| {
        let y = PlaneView::from_samples_strided(
            samples,
            w,
            h,
            SampleStride::new(49),
            format(PlaneRole::Y, packing, (1, 1)),
        )
        .unwrap();
        PlanarView::new(w, h, &[y]).unwrap()
    });
    let cfg = GoodVideoConfig::from_planar(&views[0], 36).unwrap();
    let mut direct = LowDelayGoodEncoder::new(cfg).unwrap();
    let mut from_zenpixels = LowDelayGoodEncoder::new(cfg).unwrap();
    let mut lookahead = LookaheadGoodEncoder::new(cfg).unwrap();
    let mut lookahead_zp = LookaheadGoodEncoder::new(cfg).unwrap();
    let opts = EncodeConfig::new();
    for (frame, view) in frames.iter().zip(&views) {
        let raw = KeyFramePlanes::new(frame, &[], &[]);
        assert_eq!(
            direct.encode(raw, &opts).unwrap(),
            from_zenpixels.encode_planar(view, &opts).unwrap()
        );
        assert_eq!(
            lookahead.encode(raw, &opts).unwrap(),
            lookahead_zp.encode_planar(view, &opts).unwrap()
        );
    }
    assert_eq!(
        lookahead.finish(&opts).unwrap(),
        lookahead_zp.finish(&opts).unwrap()
    );
}
