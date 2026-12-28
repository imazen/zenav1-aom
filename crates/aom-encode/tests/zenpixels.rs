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

#[cfg(feature = "zenpsy")]
mod psy_rdo_tests {
    use super::*;
    use aom_encode::psy_rdo::{
        NoMetric, PsyRdoConfig, PsyRdoError, PsyRdoRequest, PsyReconFormat,
        encode_key_frame_with_psy,
    };
    use zenpsy_api::{
        Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MapView, Metric,
        MetricError, MetricId, MetricResult, PatchSession, PreparePatchSession, PrepareReference,
        Score, ScoreScale, ScoreSpec, WarmReference, fail, implementation, zenpixels::PixelRect,
    };

    static SCORE_SPEC: ScoreSpec = ScoreSpec::new("syn_mse", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy);
    static MAP_SPEC: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy);

    struct SyntheticOut {
        score: f64,
        map: Option<(Vec<f32>, u32, u32)>,
    }

    impl Evaluation for SyntheticOut {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            core::iter::once(Score::new(&SCORE_SPEC, self.score))
        }
        fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
            self.map
                .as_ref()
                .map(|(v, w, h)| MapView::from_f32(&MAP_SPEC, v, *w, *h).unwrap())
                .into_iter()
        }
    }

    struct SyntheticMseMetric;

    struct SyntheticPrepared {
        w: usize,
        h: usize,
        ref_r: Vec<f32>,
        ref_g: Vec<f32>,
        ref_b: Vec<f32>,
    }

    struct SyntheticSession<'a> {
        parent: &'a SyntheticPrepared,
        cur_r: Vec<f32>,
        cur_g: Vec<f32>,
        cur_b: Vec<f32>,
    }

    fn extract_rgb(frame: &FrameView<'_>) -> (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>) {
        match frame {
            FrameView::Planar(pv) => {
                let w = pv.width() as usize;
                let h = pv.height() as usize;
                let planes = pv.planes();
                let mut out = [
                    vec![0.0f32; w * h],
                    vec![0.0f32; w * h],
                    vec![0.0f32; w * h],
                ];
                for (c, p) in planes.iter().take(3).enumerate() {
                    for y in 0..h {
                        let row: &[f32] = bytemuck::cast_slice(&p.row(y as u32)[..w * 4]);
                        out[c][y * w..(y + 1) * w].copy_from_slice(row);
                    }
                }
                let [r, g, b] = out;
                (w, h, r, g, b)
            }
            FrameView::Packed(px) => {
                let w = px.width() as usize;
                let h = px.height() as usize;
                let mut r = vec![0.0f32; w * h];
                let mut g = vec![0.0f32; w * h];
                let mut b = vec![0.0f32; w * h];
                for y in 0..h {
                    let row = px.row(y as u32);
                    for x in 0..w {
                        r[y * w + x] = f32::from(row[x * 3]) / 255.0;
                        g[y * w + x] = f32::from(row[x * 3 + 1]) / 255.0;
                        b[y * w + x] = f32::from(row[x * 3 + 2]) / 255.0;
                    }
                }
                (w, h, r, g, b)
            }
            _ => panic!("unexpected FrameView variant"),
        }
    }

    impl Metric for SyntheticMseMetric {
        type Output = SyntheticOut;
        fn id(&self) -> MetricId {
            MetricId::new("synthetic-mse", implementation!(1))
        }
        fn primary_map_key(&self) -> Option<&str> {
            Some("diffmap")
        }
        fn evaluate(
            &mut self,
            reference: &FrameView<'_>,
            distorted: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            self.warm_reference(reference, opts)?
                .evaluate(distorted, opts)
        }
    }

    impl PrepareReference for SyntheticMseMetric {
        type Prepared = SyntheticPrepared;
        fn warm_reference(
            &self,
            reference: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Prepared> {
            opts.checkpoint()?;
            let (w, h, ref_r, ref_g, ref_b) = extract_rgb(reference);
            Ok(SyntheticPrepared {
                w,
                h,
                ref_r,
                ref_g,
                ref_b,
            })
        }
    }

    impl WarmReference for SyntheticPrepared {
        type Output = SyntheticOut;
        fn evaluate(
            &mut self,
            distorted: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let (w, h, dr, dg, db) = extract_rgb(distorted);
            if (w, h) != (self.w, self.h) {
                return fail(MetricError::new(ErrorKind::DimensionMismatch));
            }
            let n = w * h;
            let mut map = vec![0.0f32; n];
            let mut sum = 0.0f64;
            for i in 0..n {
                let er = f64::from(self.ref_r[i] - dr[i]);
                let eg = f64::from(self.ref_g[i] - dg[i]);
                let eb = f64::from(self.ref_b[i] - db[i]);
                let w_loc = if (i / w) < h / 2 { 4.0 } else { 1.0 };
                let e = w_loc * (er * er + eg * eg + eb * eb) / 3.0;
                map[i] = e as f32;
                sum += e;
            }
            Ok(SyntheticOut {
                score: sum / n.max(1) as f64,
                map: Some((map, w as u32, h as u32)),
            })
        }
    }

    impl PreparePatchSession for SyntheticPrepared {
        type Session<'a>
            = SyntheticSession<'a>
        where
            Self: 'a;
        fn warm_patch_session<'a>(
            &'a self,
            baseline: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Session<'a>> {
            opts.checkpoint()?;
            let (w, h, cur_r, cur_g, cur_b) = extract_rgb(baseline);
            if (w, h) != (self.w, self.h) {
                return fail(MetricError::new(ErrorKind::DimensionMismatch));
            }
            Ok(SyntheticSession {
                parent: self,
                cur_r,
                cur_g,
                cur_b,
            })
        }
    }

    impl SyntheticSession<'_> {
        fn eval_with(&self, rect: Option<(PixelRect, &[f32], &[f32], &[f32])>) -> SyntheticOut {
            let w = self.parent.w;
            let h = self.parent.h;
            let mut sum = 0.0f64;
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let (r, g, b) = if let Some((rc, pr, pg, pb)) = rect
                        && x >= rc.x as usize
                        && x < (rc.x + rc.width) as usize
                        && y >= rc.y as usize
                        && y < (rc.y + rc.height) as usize
                    {
                        let pi = (y - rc.y as usize) * rc.width as usize + (x - rc.x as usize);
                        (pr[pi], pg[pi], pb[pi])
                    } else {
                        (self.cur_r[idx], self.cur_g[idx], self.cur_b[idx])
                    };
                    let er = f64::from(self.parent.ref_r[idx] - r);
                    let eg = f64::from(self.parent.ref_g[idx] - g);
                    let eb = f64::from(self.parent.ref_b[idx] - b);
                    sum += (er * er + eg * eg + eb * eb) / 3.0;
                }
            }
            SyntheticOut {
                score: sum / (w * h).max(1) as f64,
                map: None,
            }
        }
    }

    impl PatchSession for SyntheticSession<'_> {
        type Output = SyntheticOut;

        fn with_current(
            &self,
            consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
        ) -> MetricResult<()> {
            let out = self.eval_with(None);
            consumer(&EvaluationRef::new(&out))
        }

        fn reset_candidate(
            &mut self,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let (w, h, r, g, b) = extract_rgb(candidate);
            if (w, h) != (self.parent.w, self.parent.h) {
                return fail(MetricError::new(ErrorKind::DimensionMismatch));
            }
            self.cur_r = r;
            self.cur_g = g;
            self.cur_b = b;
            Ok(self.eval_with(None))
        }

        fn probe_patch(
            &mut self,
            rect: PixelRect,
            patch: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let (pw, ph, pr, pg, pb) = extract_rgb(patch);
            if pw != rect.width as usize || ph != rect.height as usize {
                return fail(MetricError::new(ErrorKind::DimensionMismatch));
            }
            Ok(self.eval_with(Some((rect, &pr, &pg, &pb))))
        }

        fn apply_patch(
            &mut self,
            rect: PixelRect,
            patch: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            opts.checkpoint()?;
            let (pw, ph, pr, pg, pb) = extract_rgb(patch);
            if pw != rect.width as usize || ph != rect.height as usize {
                return fail(MetricError::new(ErrorKind::DimensionMismatch));
            }
            for py in 0..ph {
                for px in 0..pw {
                    let dst = (rect.y as usize + py) * self.parent.w + (rect.x as usize + px);
                    let src = py * pw + px;
                    self.cur_r[dst] = pr[src];
                    self.cur_g[dst] = pg[src];
                    self.cur_b[dst] = pb[src];
                }
            }
            Ok(self.eval_with(None))
        }
    }

    fn make_textured_frame(w: usize, h: usize, bd: u8) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let shift = bd - 8;
        let mut y = vec![0u16; w * h];
        let mut u = vec![0u16; cw * ch];
        let mut v = vec![0u16; cw * ch];
        for r in 0..h {
            for c in 0..w {
                let pat = if r < h / 2 {
                    // High-frequency edge/checkerboard in top half.
                    let edge = ((c / 3) ^ (r / 3)) & 1;
                    32 + edge * 180 + ((c * 7 + r * 5) % 29)
                } else {
                    // Smooth gradient in bottom half.
                    100 + (c * 60 / w.max(1)) + (r * 40 / h.max(1))
                };
                y[r * w + c] = ((pat.min(235)) as u16) << shift;
            }
        }
        for r in 0..ch {
            for c in 0..cw {
                u[r * cw + c] = (110 + ((c * 3 + r * 5) % 36) as u16) << shift;
                v[r * cw + c] = (115 + ((c * 5 + r * 2) % 30) as u16) << shift;
            }
        }
        (y, u, v)
    }

    #[test]
    fn no_metric_preserves_bit_exact_stock_parity() {
        let (w, h) = (134, 130);
        let (y, u, v) = make_textured_frame(w, h, 8);
        let planes = KeyFramePlanes::new(&y, &u, &v);
        let mut cfg = KeyFrameConfig::allintra_speed0(w, h, 8, false, 1, 1, 36);
        cfg.cpu_used = 6;
        cfg.enable_cdef = true;
        let opts = EncodeConfig::new();
        let stock = encode_key_frame(planes, &cfg).unwrap();
        let psy_cfg = PsyRdoConfig::default();
        let req: PsyRdoRequest<'_, NoMetric, NoMetric> = PsyRdoRequest::new(&psy_cfg);
        let res = encode_key_frame_with_psy(planes, &cfg, &opts, req).unwrap();
        assert_eq!(
            res.data(),
            stock.as_slice(),
            "disabled PsyRdo must be bit-identical to stock"
        );
        assert_eq!(res.stats().iterations_run, 0);
        assert_eq!(res.stats().final_bytes, stock.len());
    }

    #[test]
    fn tier2_and_tier3_roundtrip_8bit_and_10bit_non_aligned() {
        for &bd in &[8u8, 10u8] {
            let (w, h) = (134, 130);
            let (y, u, v) = make_textured_frame(w, h, bd);
            let planes = KeyFramePlanes::new(&y, &u, &v);
            let mut cfg = KeyFrameConfig::allintra_speed0(w, h, bd, false, 1, 1, 40);
            cfg.cpu_used = 4;
            cfg.enable_cdef = true;
            cfg.enable_restoration = true;
            cfg.sb_size_128 = false; // 64x64 SBs so 134x130 has 3x3 SBs for delta_q!
            let opts = EncodeConfig::new();

            let psy_cfg = PsyRdoConfig::new()
                .with_iterations(2)
                .with_sb_q_strength(0.25)
                .with_patch_cdef_rdo(true)
                .with_patch_lr_rdo(true)
                .with_recon_format(if bd == 8 {
                    PsyReconFormat::LinearRgbF32Planar
                } else {
                    PsyReconFormat::SrgbU8Packed
                });

            let metric = SyntheticMseMetric;
            let req = PsyRdoRequest::new(&psy_cfg)
                .with_primary(&metric)
                .with_patch_metric(&metric);
            let res = encode_key_frame_with_psy(planes, &cfg, &opts, req).unwrap();
            assert!(res.stats().iterations_run >= 1);
            assert!(res.stats().baseline_loss.is_some_and(f64::is_finite));
            assert!(res.stats().final_loss.is_some_and(f64::is_finite));

            // Normative decode check with independent aom-decode.
            let decoded = decode_frame_obus(res.data()).expect("aom-decode must decode psy OBU");
            assert_eq!(decoded.width as usize, w);
            assert_eq!(decoded.height as usize, h);
            assert_eq!(decoded.bit_depth, i32::from(bd));
        }
    }

    #[test]
    fn psy_rdo_honors_cancellation_and_config_validation() {
        let (w, h) = (64, 64);
        let (y, u, v) = make_textured_frame(w, h, 8);
        let planes = KeyFramePlanes::new(&y, &u, &v);
        let mut cfg = KeyFrameConfig::allintra_speed0(w, h, 8, false, 1, 1, 36);
        cfg.cpu_used = 6;
        let opts = EncodeConfig::new();
        let bad = PsyRdoConfig::new().with_lambda_strength(-1.0);
        let err =
            encode_key_frame_with_psy(planes, &cfg, &opts, PsyRdoRequest::new(&bad)).unwrap_err();
        assert!(matches!(err.error(), PsyRdoError::InvalidConfig(_)));

        struct AlwaysStop;
        impl enough::Stop for AlwaysStop {
            fn check(&self) -> Result<(), enough::StopReason> {
                Err(enough::StopReason::Cancelled)
            }
        }
        let stop = AlwaysStop;
        let stop_opts = EncodeConfig::new().with_stop(&stop);
        let psy_cfg = PsyRdoConfig::default();
        let metric = SyntheticMseMetric;
        let req = PsyRdoRequest::new(&psy_cfg).with_primary(&metric);
        let err = encode_key_frame_with_psy(planes, &cfg, &stop_opts, req).unwrap_err();
        assert!(matches!(
            err.error(),
            PsyRdoError::Encode(KeyFrameError::Cancelled(_))
        ));
    }
}
