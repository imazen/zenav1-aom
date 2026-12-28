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
        #[allow(clippy::type_complexity)]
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

    #[test]
    fn zenpsy_013_contract_fail_fast_auto_format_rdo_score_try_staged_and_error_prop() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use zenpixels::{ColorSpace, Primaries, SampleType};
        use zenpsy_api::{
            InputFormatPreference, PatchDecision, SpatialPooling, StageDecision, StagedPatchSession,
        };

        let (w, h) = (134usize, 130usize);
        let (y, u, v) = make_textured_frame(w, h, 8);
        let planes = KeyFramePlanes::new(&y, &u, &v);
        let mut cfg = KeyFrameConfig::allintra_speed0(w, h, 8, false, 1, 1, 42);
        cfg.cpu_used = 4;
        cfg.enable_cdef = true;
        cfg.enable_restoration = true;
        cfg.sb_size_128 = false;
        let opts = EncodeConfig::new();

        // 1. Fail-fast on `!supports_patch_session()` BEFORE warming primary Tier-2 reference.
        struct CountingPrimary {
            warm_calls: Arc<AtomicUsize>,
            saw_linear_planar: Arc<AtomicUsize>,
        }
        impl Metric for CountingPrimary {
            type Output = SyntheticOut;
            fn id(&self) -> MetricId {
                MetricId::new("aom.counting_primary", implementation!(1))
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                SyntheticMseMetric.evaluate(r, c, o)
            }
        }
        impl PrepareReference for CountingPrimary {
            type Prepared = SyntheticPrepared;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<SyntheticPrepared> {
                self.warm_calls.fetch_add(1, Ordering::Relaxed);
                if matches!(r, FrameView::Planar(_)) {
                    self.saw_linear_planar.fetch_add(1, Ordering::Relaxed);
                }
                SyntheticMseMetric.warm_reference(r, o)
            }
        }

        struct NoPatchSupportMetric;
        struct NoPatchSupportPrep;
        struct UnreachableSess;
        impl Metric for NoPatchSupportMetric {
            type Output = SyntheticOut;
            fn id(&self) -> MetricId {
                MetricId::new("aom.no_patch_support", implementation!(1))
            }
            fn evaluate(
                &mut self,
                _: &FrameView<'_>,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                unreachable!()
            }
        }
        impl PrepareReference for NoPatchSupportMetric {
            type Prepared = NoPatchSupportPrep;
            fn warm_reference(
                &self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<NoPatchSupportPrep> {
                Ok(NoPatchSupportPrep)
            }
        }
        impl WarmReference for NoPatchSupportPrep {
            type Output = SyntheticOut;
            fn evaluate(
                &mut self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                unreachable!()
            }
        }
        impl PatchSession for UnreachableSess {
            type Output = SyntheticOut;
            fn with_current(
                &self,
                _: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                unreachable!()
            }
            fn reset_candidate(
                &mut self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                unreachable!()
            }
            fn probe_patch(
                &mut self,
                _: PixelRect,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                unreachable!()
            }
            fn apply_patch(
                &mut self,
                _: PixelRect,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                unreachable!()
            }
        }
        impl PreparePatchSession for NoPatchSupportPrep {
            type Session<'a> = UnreachableSess;
            fn supports_patch_session(&self) -> bool {
                false
            }
            fn warm_patch_session(
                &self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<UnreachableSess> {
                fail(MetricError::new(ErrorKind::UnsupportedRequest))
            }
        }

        let primary_warms = Arc::new(AtomicUsize::new(0));
        let cp = CountingPrimary {
            warm_calls: Arc::clone(&primary_warms),
            saw_linear_planar: Arc::new(AtomicUsize::new(0)),
        };
        let ff_err = encode_key_frame_with_psy(
            planes,
            &cfg,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new())
                .with_primary(&cp)
                .with_patch_metric(&NoPatchSupportMetric),
        )
        .unwrap_err();
        assert!(
            matches!(
                ff_err.error(),
                PsyRdoError::Metric(me) if me.kind() == ErrorKind::UnsupportedRequest
            ),
            "must fail fast with UnsupportedRequest, got: {:?}",
            ff_err.error()
        );
        assert_eq!(
            primary_warms.load(Ordering::Relaxed),
            0,
            "fail-fast must abort before warming primary reference"
        );

        // 2. PatchSession error propagation (NEVER silently swallowed!).
        struct FailingPatchMetric;
        struct FailingPatchPrep;
        impl Metric for FailingPatchMetric {
            type Output = SyntheticOut;
            fn id(&self) -> MetricId {
                MetricId::new("aom.failing_patch", implementation!(1))
            }
            fn evaluate(
                &mut self,
                _: &FrameView<'_>,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                unreachable!()
            }
        }
        impl PrepareReference for FailingPatchMetric {
            type Prepared = FailingPatchPrep;
            fn warm_reference(
                &self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<FailingPatchPrep> {
                Ok(FailingPatchPrep)
            }
        }
        impl WarmReference for FailingPatchPrep {
            type Output = SyntheticOut;
            fn evaluate(
                &mut self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                unreachable!()
            }
        }
        impl PreparePatchSession for FailingPatchPrep {
            type Session<'a> = UnreachableSess;
            fn warm_patch_session(
                &self,
                _: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<UnreachableSess> {
                fail(
                    MetricError::new(ErrorKind::Internal)
                        .with_message("injected patch session failure"),
                )
            }
        }

        let prop_err = encode_key_frame_with_psy(
            planes,
            &cfg,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&FailingPatchMetric),
        )
        .unwrap_err();
        assert!(
            matches!(
                prop_err.error(),
                PsyRdoError::Metric(me) if me.kind() == ErrorKind::Internal
            ),
            "patch session errors must propagate as PsyRdoError::Metric, got: {:?}",
            prop_err.error()
        );

        // 3. Map-less StagedPatchSession metric with Max-first + Mean ("p1") + Lp2 ("p2"):
        //    - Single warm_reference + single warm_patch_session reused via reset_candidate across CDEF & LR,
        //    - Auto picks SrgbU8Packed on 8-bit BT.709 SDR and LinearRgbF32Planar on 10-bit / Display P3 / mono,
        //    - rdo_score() picks "p1" (ignoring flat Max and inverted "p2"),
        //    - try_patch used on 1-alt decisions, stage_patch + commit_staged on >=2-alt (0 apply_patch calls).
        #[derive(Default)]
        struct StagedStats {
            warm_refs: AtomicUsize,
            sessions_created: AtomicUsize,
            resets: AtomicUsize,
            try_calls: AtomicUsize,
            stage_calls: AtomicUsize,
            commit_staged_calls: AtomicUsize,
            apply_calls: AtomicUsize,
            saw_srgb_u8: AtomicUsize,
            saw_linear_planar: AtomicUsize,
            saw_display_p3: AtomicUsize,
            stop_seen_in_metric: AtomicBool,
        }
        static SPEC_MAX: ScoreSpec = ScoreSpec::new("m.max", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::PerceptualDistance)
            .with_spatial_pooling(SpatialPooling::Max);
        static SPEC_P1: ScoreSpec = ScoreSpec::new("m.p1", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::PerceptualDistance)
            .with_spatial_pooling(SpatialPooling::Mean);
        static SPEC_P2: ScoreSpec = ScoreSpec::new("m.p2", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::PerceptualDistance)
            .with_spatial_pooling(SpatialPooling::Lp(2));

        struct MultiOut {
            p1: f64,
        }
        impl Evaluation for MultiOut {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                [
                    Score::new(&SPEC_MAX, 1.0),
                    Score::new(&SPEC_P1, self.p1),
                    Score::new(&SPEC_P2, (1.0 - self.p1).max(0.0)),
                ]
                .into_iter()
            }
        }
        fn grad_out(w: usize, h: usize, r: &[f32]) -> MultiOut {
            let mut g = 0.0f64;
            for y in 0..h {
                for x in 1..w {
                    g += f64::from((r[y * w + x] - r[y * w + x - 1]).abs());
                }
            }
            MultiOut {
                p1: (1.0 - g / ((w * h).max(1) as f64)).max(0.0),
            }
        }
        fn record_fmt(f: &FrameView<'_>, st: &StagedStats) {
            match f {
                FrameView::Packed(p) => {
                    if p.format().layout().sample() == SampleType::U8 {
                        st.saw_srgb_u8.fetch_add(1, Ordering::Relaxed);
                    }
                    if matches!(
                        p.format().color(),
                        ColorSpace::Rgb {
                            primaries: Primaries::DisplayP3,
                            ..
                        }
                    ) {
                        st.saw_display_p3.fetch_add(1, Ordering::Relaxed);
                    }
                }
                FrameView::Planar(pv) => {
                    st.saw_linear_planar.fetch_add(1, Ordering::Relaxed);
                    if matches!(
                        pv.color(),
                        Some(ColorSpace::Rgb {
                            primaries: Primaries::DisplayP3,
                            ..
                        })
                    ) {
                        st.saw_display_p3.fetch_add(1, Ordering::Relaxed);
                    }
                }
                _ => {}
            }
        }
        struct StagedMapless {
            pref: InputFormatPreference,
            stats: Arc<StagedStats>,
            trip_stop: Option<Arc<AtomicBool>>,
        }
        struct StagedMaplessPrep {
            w: usize,
            h: usize,
            stats: Arc<StagedStats>,
        }
        struct StagedMaplessSess<'a> {
            p: &'a StagedMaplessPrep,
            cur_r: Vec<f32>,
            staged: Option<Vec<f32>>,
        }
        impl Metric for StagedMapless {
            type Output = MultiOut;
            fn id(&self) -> MetricId {
                MetricId::new("aom.staged_mapless", implementation!(1))
            }
            fn preferred_input_format(&self) -> InputFormatPreference {
                self.pref
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<MultiOut> {
                self.warm_reference(r, o)?.evaluate(c, o)
            }
        }
        impl PrepareReference for StagedMapless {
            type Prepared = StagedMaplessPrep;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<StagedMaplessPrep> {
                if let Some(flag) = &self.trip_stop {
                    flag.store(true, Ordering::Relaxed);
                }
                if o.checkpoint().is_err() {
                    self.stats
                        .stop_seen_in_metric
                        .store(true, Ordering::Relaxed);
                    return o.checkpoint().map(|()| unreachable!());
                }
                self.stats.warm_refs.fetch_add(1, Ordering::Relaxed);
                record_fmt(r, &self.stats);
                let (w, h, _, _, _) = extract_rgb(r);
                Ok(StagedMaplessPrep {
                    w,
                    h,
                    stats: Arc::clone(&self.stats),
                })
            }
        }
        impl WarmReference for StagedMaplessPrep {
            type Output = MultiOut;
            fn evaluate(&mut self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<MultiOut> {
                o.checkpoint()?;
                if o.diagnostics() {
                    return fail(MetricError::new(ErrorKind::NoMap));
                }
                let (w, h, r, _, _) = extract_rgb(c);
                Ok(grad_out(w, h, &r))
            }
        }
        impl PreparePatchSession for StagedMaplessPrep {
            type Session<'a> = StagedMaplessSess<'a>;
            fn warm_patch_session<'a>(
                &'a self,
                b: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<StagedMaplessSess<'a>> {
                o.checkpoint()?;
                self.stats.sessions_created.fetch_add(1, Ordering::Relaxed);
                record_fmt(b, &self.stats);
                let (_, _, cur_r, _, _) = extract_rgb(b);
                Ok(StagedMaplessSess {
                    p: self,
                    cur_r,
                    staged: None,
                })
            }
        }
        impl StagedMaplessSess<'_> {
            fn patched(&self, rect: PixelRect, patch: &FrameView<'_>) -> Vec<f32> {
                let (pw, ph, pr, _, _) = extract_rgb(patch);
                let mut tmp = self.cur_r.clone();
                let x0 = rect.x as usize;
                let y0 = rect.y as usize;
                for dy in 0..ph {
                    for dx in 0..pw {
                        tmp[(y0 + dy) * self.p.w + (x0 + dx)] = pr[dy * pw + dx];
                    }
                }
                tmp
            }
        }
        impl PatchSession for StagedMaplessSess<'_> {
            type Output = MultiOut;
            fn with_current(
                &self,
                f: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                f(&EvaluationRef::new(&grad_out(
                    self.p.w,
                    self.p.h,
                    &self.cur_r,
                )))
            }
            fn reset_candidate(
                &mut self,
                b: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<MultiOut> {
                o.checkpoint()?;
                self.p.stats.resets.fetch_add(1, Ordering::Relaxed);
                self.staged = None;
                let (_, _, cur_r, _, _) = extract_rgb(b);
                self.cur_r = cur_r;
                Ok(grad_out(self.p.w, self.p.h, &self.cur_r))
            }
            fn probe_patch(
                &mut self,
                r: PixelRect,
                p: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<MultiOut> {
                o.checkpoint()?;
                let tmp = self.patched(r, p);
                Ok(grad_out(self.p.w, self.p.h, &tmp))
            }
            fn apply_patch(
                &mut self,
                r: PixelRect,
                p: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<MultiOut> {
                o.checkpoint()?;
                self.p.stats.apply_calls.fetch_add(1, Ordering::Relaxed);
                self.cur_r = self.patched(r, p);
                self.staged = None;
                Ok(grad_out(self.p.w, self.p.h, &self.cur_r))
            }
            fn try_patch(
                &mut self,
                r: PixelRect,
                p: &FrameView<'_>,
                o: EvalOpts<'_>,
                decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
            ) -> MetricResult<PatchDecision> {
                o.checkpoint()?;
                self.p.stats.try_calls.fetch_add(1, Ordering::Relaxed);
                let tmp = self.patched(r, p);
                let out = grad_out(self.p.w, self.p.h, &tmp);
                let dec = decide(&EvaluationRef::new(&out))?;
                if dec == PatchDecision::Commit {
                    self.cur_r = tmp;
                    self.staged = None;
                }
                Ok(dec)
            }
            fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = MultiOut>> {
                Some(self)
            }
            fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = MultiOut>> {
                Some(self)
            }
        }
        impl StagedPatchSession for StagedMaplessSess<'_> {
            fn has_staged(&self) -> bool {
                self.staged.is_some()
            }
            fn stage_patch(
                &mut self,
                r: PixelRect,
                p: &FrameView<'_>,
                o: EvalOpts<'_>,
                decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
            ) -> MetricResult<StageDecision> {
                o.checkpoint()?;
                self.p.stats.stage_calls.fetch_add(1, Ordering::Relaxed);
                let tmp = self.patched(r, p);
                let out = grad_out(self.p.w, self.p.h, &tmp);
                let dec = decide(&EvaluationRef::new(&out))?;
                if dec == StageDecision::KeepAsBest {
                    self.staged = Some(tmp);
                }
                Ok(dec)
            }
            fn commit_staged(&mut self) -> MetricResult<()> {
                self.p
                    .stats
                    .commit_staged_calls
                    .fetch_add(1, Ordering::Relaxed);
                self.cur_r = self.staged.take().expect("staged");
                Ok(())
            }
            fn discard_staged(&mut self) {
                self.staged = None;
            }
        }

        // 3a. Standalone Tier-3 on 8-bit BT.709 SDR:
        //     - Auto chooses SrgbU8Packed
        //     - Single warm_reference + single warm_patch_session reused via reset_candidate
        //     - Stage/try_patch used with ZERO apply_patch calls
        let st_8 = Arc::new(StagedStats::default());
        let m_8 = StagedMapless {
            pref: InputFormatPreference::SrgbU8Packed,
            stats: Arc::clone(&st_8),
            trip_stop: None,
        };
        let mut cfg_sdr = cfg;
        cfg_sdr.color.color_primaries = 1;
        cfg_sdr.color.transfer_characteristics = 13;
        let out_t3 = encode_key_frame_with_psy(
            planes,
            &cfg_sdr,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new().with_rate_weight(0.0)).with_patch_metric(&m_8),
        )
        .unwrap();
        assert_eq!(out_t3.stats().iterations_run, 0);
        assert_eq!(
            st_8.warm_refs.load(Ordering::Relaxed),
            1,
            "single warm_reference across CDEF+LR"
        );
        assert_eq!(
            st_8.sessions_created.load(Ordering::Relaxed),
            1,
            "single PatchSession reused across CDEF+LR"
        );
        assert!(
            st_8.saw_srgb_u8.load(Ordering::Relaxed) >= 2,
            "Auto must honor SrgbU8Packed on 8-bit BT.709"
        );
        assert!(
            st_8.stage_calls.load(Ordering::Relaxed) + st_8.try_calls.load(Ordering::Relaxed) > 0,
            "Tier-3 must use stage_patch/try_patch"
        );
        assert_eq!(
            st_8.apply_calls.load(Ordering::Relaxed),
            0,
            "staged session must not call apply_patch"
        );
        let dec = decode_frame_obus(out_t3.data()).expect("decode standalone T3 OBU");
        assert_eq!((dec.width as usize, dec.height as usize), (w, h));

        // 3b. 10-bit HBD & 8-bit Display P3 under Auto MUST ignore SrgbU8Packed!
        let (y10, u10, v10) = make_textured_frame(w, h, 10);
        let planes10 = KeyFramePlanes::new(&y10, &u10, &v10);
        let mut cfg10 = KeyFrameConfig::allintra_speed0(w, h, 10, false, 1, 1, 42);
        cfg10.cpu_used = 6;
        cfg10.enable_cdef = true;
        cfg10.color.color_primaries = 1;
        let st_10 = Arc::new(StagedStats::default());
        let m_10 = StagedMapless {
            pref: InputFormatPreference::SrgbU8Packed,
            stats: Arc::clone(&st_10),
            trip_stop: None,
        };
        let out_10 = encode_key_frame_with_psy(
            planes10,
            &cfg10,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new().with_rate_weight(0.0)).with_patch_metric(&m_10),
        )
        .unwrap();
        assert_eq!(
            st_10.saw_srgb_u8.load(Ordering::Relaxed),
            0,
            "Auto must not truncate 10-bit to u8"
        );
        assert!(st_10.saw_linear_planar.load(Ordering::Relaxed) >= 1);
        let dec10 = decode_frame_obus(out_10.data()).expect("decode 10-bit T3 OBU");
        assert_eq!(dec10.bit_depth, 10);

        let mut cfg_p3 = cfg_sdr;
        cfg_p3.cpu_used = 6;
        cfg_p3.color.color_primaries = 12; // Display P3
        let st_p3 = Arc::new(StagedStats::default());
        let m_p3 = StagedMapless {
            pref: InputFormatPreference::SrgbU8Packed,
            stats: Arc::clone(&st_p3),
            trip_stop: None,
        };
        encode_key_frame_with_psy(
            planes,
            &cfg_p3,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new().with_rate_weight(0.0)).with_patch_metric(&m_p3),
        )
        .unwrap();
        assert_eq!(
            st_p3.saw_srgb_u8.load(Ordering::Relaxed),
            0,
            "Auto must ignore SrgbU8Packed on Display P3"
        );
        assert!(
            st_p3.saw_display_p3.load(Ordering::Relaxed) >= 1,
            "Display P3 primaries must be preserved"
        );

        // 3c. Split with_patch_recon_format / with_patch_score_key on heterogeneous Tier-2 + Tier-3.
        let p_planar = Arc::new(AtomicUsize::new(0));
        let cp2 = CountingPrimary {
            warm_calls: Arc::new(AtomicUsize::new(0)),
            saw_linear_planar: Arc::clone(&p_planar),
        };
        let st_hetero = Arc::new(StagedStats::default());
        let m_hetero = StagedMapless {
            pref: InputFormatPreference::LinearRgbF32Planar,
            stats: Arc::clone(&st_hetero),
            trip_stop: None,
        };
        let h_cfg = PsyRdoConfig::new()
            .with_iterations(1)
            .with_recon_format(PsyReconFormat::LinearRgbF32Planar)
            .with_patch_recon_format(PsyReconFormat::SrgbU8Packed)
            .with_patch_score_key("m.p1");
        let out_h = encode_key_frame_with_psy(
            planes,
            &cfg_sdr,
            &opts,
            PsyRdoRequest::new(&h_cfg)
                .with_primary(&cp2)
                .with_patch_metric(&m_hetero),
        )
        .unwrap();
        assert_eq!(
            p_planar.load(Ordering::Relaxed),
            1,
            "primary must receive LinearRgbF32Planar"
        );
        assert!(
            st_hetero.saw_srgb_u8.load(Ordering::Relaxed) >= 2,
            "patch must receive SrgbU8Packed"
        );
        let dec_h = decode_frame_obus(out_h.data()).expect("decode hetero T2+T3 OBU");
        assert_eq!((dec_h.width as usize, dec_h.height as usize), (w, h));

        // 3d. Mistyped patch score key returns UnsupportedRequest naming the key.
        let bad_key = encode_key_frame_with_psy(
            planes,
            &cfg_sdr,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new().with_patch_score_key("missing.key"))
                .with_patch_metric(&m_8),
        )
        .unwrap_err();
        assert!(
            matches!(
                bad_key.error(),
                PsyRdoError::Metric(me)
                    if me.kind() == ErrorKind::UnsupportedRequest
                        && me.to_string().contains("missing.key")
            ),
            "mistyped score key must return UnsupportedRequest naming key, got: {:?}",
            bad_key.error()
        );

        // 3e. Combined stop + pulse reaches metric opts.checkpoint().
        struct FlagStop(Arc<AtomicBool>);
        impl enough::Stop for FlagStop {
            fn check(&self) -> Result<(), enough::StopReason> {
                if self.0.load(Ordering::Relaxed) {
                    Err(enough::StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
            fn may_stop(&self) -> bool {
                true
            }
        }
        let trip = Arc::new(AtomicBool::new(false));
        let st_stop = Arc::new(StagedStats::default());
        let m_stop = StagedMapless {
            pref: InputFormatPreference::LinearRgbF32Planar,
            stats: Arc::clone(&st_stop),
            trip_stop: Some(Arc::clone(&trip)),
        };
        let fstop = FlagStop(trip);
        let combo_opts = EncodeConfig::new()
            .with_pulse(&how_far::NoPulse)
            .with_stop(&fstop);
        let cancel_err = encode_key_frame_with_psy(
            planes,
            &cfg_sdr,
            &combo_opts,
            PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&m_stop),
        )
        .unwrap_err();
        assert!(
            matches!(
                cancel_err.error(),
                PsyRdoError::Encode(KeyFrameError::Cancelled(_))
            ),
            "combined stop + pulse must unify onto Encode(Cancelled), got: {:?}",
            cancel_err.error()
        );
        assert!(
            st_stop.stop_seen_in_metric.load(Ordering::Relaxed),
            "stop must reach metric opts.checkpoint() even when pulse is also set"
        );
    }

    #[test]
    fn zenpsy_013_preflight_strides_superres_sb128_hdr_and_decoded_loss_parity() {
        use aom_encode::key_frame::EncodeLimits;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use zenpixels::{ColorSpace, DiffuseWhite, Transfer};
        use zenpsy_api::{StageDecision, StagedPatchSession};

        let (w, h) = (134usize, 130usize);
        let (y, u, v) = make_textured_frame(w, h, 8);
        let mut cfg = KeyFrameConfig::allintra_speed0(w, h, 8, false, 1, 1, 42);
        cfg.cpu_used = 4;
        cfg.enable_cdef = true;
        cfg.enable_restoration = true;
        cfg.color.color_primaries = 1;
        cfg.color.transfer_characteristics = 13;
        let opts = EncodeConfig::new();

        // Counting metric to prove preflight failures invoke ZERO metric calls.
        struct CountMetric {
            warm_calls: Arc<AtomicUsize>,
            last_cs: Arc<std::sync::Mutex<Option<ColorSpace>>>,
            max_sample: Arc<std::sync::Mutex<f32>>,
        }
        struct CountPrep {
            w: usize,
            h: usize,
            ref_r: Vec<f32>,
            ref_g: Vec<f32>,
            ref_b: Vec<f32>,
        }
        struct CountSess<'a> {
            p: &'a CountPrep,
            cur_r: Vec<f32>,
            cur_g: Vec<f32>,
            cur_b: Vec<f32>,
            best: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        }
        impl CountPrep {
            fn eval_rgb(&self, r: &[f32], g: &[f32], b: &[f32], want_map: bool) -> SyntheticOut {
                let mut sum = 0.0f64;
                let mut map = if want_map {
                    Vec::with_capacity(self.w * self.h)
                } else {
                    Vec::new()
                };
                for i in 0..self.w * self.h {
                    let dr = f64::from(r[i] - self.ref_r[i]);
                    let dg = f64::from(g[i] - self.ref_g[i]);
                    let db = f64::from(b[i] - self.ref_b[i]);
                    let e = dr * dr + dg * dg + db * db;
                    sum += e;
                    if want_map {
                        map.push(e as f32);
                    }
                }
                SyntheticOut {
                    score: sum / ((self.w * self.h).max(1) as f64),
                    map: want_map.then_some((map, self.w as u32, self.h as u32)),
                }
            }
        }
        impl Metric for CountMetric {
            type Output = SyntheticOut;
            fn id(&self) -> MetricId {
                MetricId::new("aom.count_exact", implementation!(1))
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                self.warm_reference(r, o)?.evaluate(c, o)
            }
        }
        impl PrepareReference for CountMetric {
            type Prepared = CountPrep;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<CountPrep> {
                self.warm_calls.fetch_add(1, Ordering::Relaxed);
                let cs = match r {
                    FrameView::Planar(pv) => pv.color().cloned(),
                    FrameView::Packed(p) => Some(p.format().color().clone()),
                    _ => None,
                };
                *self.last_cs.lock().unwrap() = cs;
                let (w, h, rr, rg, rb) = extract_rgb(r);
                let mx = rr
                    .iter()
                    .chain(&rg)
                    .chain(&rb)
                    .copied()
                    .fold(0.0f32, f32::max);
                *self.max_sample.lock().unwrap() = mx;
                Ok(CountPrep {
                    w,
                    h,
                    ref_r: rr,
                    ref_g: rg,
                    ref_b: rb,
                })
            }
        }
        impl WarmReference for CountPrep {
            type Output = SyntheticOut;
            fn evaluate(
                &mut self,
                c: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                let (_, _, cr, cg, cb) = extract_rgb(c);
                Ok(self.eval_rgb(&cr, &cg, &cb, o.diagnostics()))
            }
        }
        impl PreparePatchSession for CountPrep {
            type Session<'a> = CountSess<'a>;
            fn warm_patch_session(
                &self,
                b: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<CountSess<'_>> {
                let (_, _, cur_r, cur_g, cur_b) = extract_rgb(b);
                Ok(CountSess {
                    p: self,
                    cur_r,
                    cur_g,
                    cur_b,
                    best: None,
                })
            }
        }
        impl CountSess<'_> {
            fn patched(
                &self,
                rect: PixelRect,
                f: &FrameView<'_>,
            ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let (pw, ph, pr, pg, pb) = extract_rgb(f);
                let (mut tr, mut tg, mut tb) =
                    (self.cur_r.clone(), self.cur_g.clone(), self.cur_b.clone());
                let (x0, y0) = (rect.x as usize, rect.y as usize);
                for dy in 0..ph {
                    for dx in 0..pw {
                        let di = (y0 + dy) * self.p.w + (x0 + dx);
                        let si = dy * pw + dx;
                        tr[di] = pr[si];
                        tg[di] = pg[si];
                        tb[di] = pb[si];
                    }
                }
                (tr, tg, tb)
            }
        }
        impl PatchSession for CountSess<'_> {
            type Output = SyntheticOut;
            fn with_current(
                &self,
                f: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                f(&EvaluationRef::new(&self.p.eval_rgb(
                    &self.cur_r,
                    &self.cur_g,
                    &self.cur_b,
                    false,
                )))
            }
            fn reset_candidate(
                &mut self,
                b: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                self.best = None;
                let (_, _, r, g, b) = extract_rgb(b);
                self.cur_r = r;
                self.cur_g = g;
                self.cur_b = b;
                Ok(self
                    .p
                    .eval_rgb(&self.cur_r, &self.cur_g, &self.cur_b, false))
            }
            fn probe_patch(
                &mut self,
                rect: PixelRect,
                f: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                let (tr, tg, tb) = self.patched(rect, f);
                Ok(self.p.eval_rgb(&tr, &tg, &tb, false))
            }
            fn apply_patch(
                &mut self,
                rect: PixelRect,
                f: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<SyntheticOut> {
                let (tr, tg, tb) = self.patched(rect, f);
                self.cur_r = tr;
                self.cur_g = tg;
                self.cur_b = tb;
                self.best = None;
                Ok(self
                    .p
                    .eval_rgb(&self.cur_r, &self.cur_g, &self.cur_b, false))
            }
            fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = SyntheticOut>> {
                Some(self)
            }
            fn as_staged_mut(
                &mut self,
            ) -> Option<&mut dyn StagedPatchSession<Output = SyntheticOut>> {
                Some(self)
            }
        }
        impl StagedPatchSession for CountSess<'_> {
            fn has_staged(&self) -> bool {
                self.best.is_some()
            }
            fn stage_patch(
                &mut self,
                rect: PixelRect,
                f: &FrameView<'_>,
                _: EvalOpts<'_>,
                d: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
            ) -> MetricResult<StageDecision> {
                let t = self.patched(rect, f);
                let out = self.p.eval_rgb(&t.0, &t.1, &t.2, false);
                let dec = d(&EvaluationRef::new(&out))?;
                if dec == StageDecision::KeepAsBest {
                    self.best = Some(t);
                }
                Ok(dec)
            }
            fn commit_staged(&mut self) -> MetricResult<()> {
                let (r, g, b) = self.best.take().expect("staged");
                self.cur_r = r;
                self.cur_g = g;
                self.cur_b = b;
                Ok(())
            }
            fn discard_staged(&mut self) {
                self.best = None;
            }
        }

        let warm_calls = Arc::new(AtomicUsize::new(0));
        let last_cs = Arc::new(std::sync::Mutex::new(None));
        let max_sample = Arc::new(std::sync::Mutex::new(0.0f32));
        let cm = CountMetric {
            warm_calls: Arc::clone(&warm_calls),
            last_cs: Arc::clone(&last_cs),
            max_sample: Arc::clone(&max_sample),
        };

        // P1 #1: Short Y, short V, small stride, and max_pixels must fail cleanly with 0 metric calls!
        let short_y = KeyFramePlanes::new(&y[..y.len() - 10], &u, &v);
        assert!(matches!(
            encode_key_frame_with_psy(
                short_y,
                &cfg,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm)
            )
            .unwrap_err()
            .error(),
            PsyRdoError::Encode(KeyFrameError::PlaneSize { plane: 0, .. })
        ));
        let short_v = KeyFramePlanes::new(&y, &u, &v[..v.len() - 4]);
        assert!(matches!(
            encode_key_frame_with_psy(
                short_v,
                &cfg,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm)
            )
            .unwrap_err()
            .error(),
            PsyRdoError::Encode(KeyFrameError::PlaneSize { plane: 2, .. })
        ));
        let bad_stride =
            KeyFramePlanes::new(&y, &u, &v).with_strides([w - 2, w.div_ceil(2), w.div_ceil(2)]);
        assert!(matches!(
            encode_key_frame_with_psy(
                bad_stride,
                &cfg,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm)
            )
            .unwrap_err()
            .error(),
            PsyRdoError::Encode(KeyFrameError::PlaneStride { plane: 0, .. })
        ));
        let tiny_lim = EncodeConfig::new().with_limits(EncodeLimits::new().with_max_pixels(100));
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg,
                &tiny_lim,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm)
            )
            .unwrap_err()
            .error(),
            PsyRdoError::Encode(KeyFrameError::LimitExceeded { .. })
        ));

        // P1 #3: Superres must be refused with Unsupported and 0 metric calls.
        let mut cfg_sr = cfg;
        cfg_sr.enable_cdef = false;
        cfg_sr.enable_restoration = false;
        cfg_sr.superres_denom = 12;
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg_sr,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_primary(&cm)
            )
            .unwrap_err()
            .error(),
            PsyRdoError::Encode(KeyFrameError::Unsupported(_))
        ));

        // Config validation ranges (iterations > 8, max_sb_delta_q < 0, patch with both toggles off).
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new().with_iterations(9))
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(_)
        ));
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new().with_max_sb_delta_q(-1))
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(_)
        ));
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg,
                &opts,
                PsyRdoRequest::new(
                    &PsyRdoConfig::new()
                        .with_patch_cdef_rdo(false)
                        .with_patch_lr_rdo(false)
                )
                .with_patch_metric(&cm)
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(_)
        ));
        assert_eq!(
            warm_calls.load(Ordering::Relaxed),
            0,
            "preflight checks must run before any metric call"
        );

        // P1 #2: Three distinct strides (stride_y != stride_u != stride_v) must produce
        // bit-identical bitstream and identical losses to tight planes!
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let (sy, su, sv) = (w + 17, cw + 11, cw + 29);
        let mut yp = vec![240u16; sy * h];
        let mut up = vec![200u16; su * ch];
        let mut vp = vec![50u16; sv * ch];
        for r in 0..h {
            yp[r * sy..r * sy + w].copy_from_slice(&y[r * w..(r + 1) * w]);
        }
        for r in 0..ch {
            up[r * su..r * su + cw].copy_from_slice(&u[r * cw..(r + 1) * cw]);
            vp[r * sv..r * sv + cw].copy_from_slice(&v[r * cw..(r + 1) * cw]);
        }
        let psy_t3 = PsyRdoConfig::new().with_rate_weight(0.0);
        let out_tight = encode_key_frame_with_psy(
            KeyFramePlanes::new(&y, &u, &v),
            &cfg,
            &opts,
            PsyRdoRequest::new(&psy_t3).with_patch_metric(&cm),
        )
        .unwrap();
        let out_padded = encode_key_frame_with_psy(
            KeyFramePlanes::new(&yp, &up, &vp).with_strides([sy, su, sv]),
            &cfg,
            &opts,
            PsyRdoRequest::new(&psy_t3).with_patch_metric(&cm),
        )
        .unwrap();
        assert_eq!(
            out_tight.data(),
            out_padded.data(),
            "3 distinct strides must match tight planes bit-for-bit"
        );
        assert!(
            (out_tight.stats().final_loss.unwrap() - out_padded.stats().final_loss.unwrap()).abs()
                < 1e-12
        );

        // Decoded-frame exact `final_loss` parity via independent aom-decode on:
        // (a) CDEF+LR, (b) CDEF-only with active LR, (c) sb_size_128 = true (P1 #4)!
        let score_decoded =
            |obu: &[u8], cfg_i: &KeyFrameConfig, sy_i: &[u16], su_i: &[u16], sv_i: &[u16]| -> f64 {
                let dec = decode_frame_obus(obu).expect("independent aom-decode");
                let dec_w = dec.width as usize;
                let dec_h = dec.height as usize;
                let to_lin = |py: &[u16],
                              pu: &[u16],
                              pv: &[u16],
                              st_y: usize,
                              st_uv: usize|
                 -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                    let mut r_o = vec![0.0f32; dec_w * dec_h];
                    let mut g_o = vec![0.0f32; dec_w * dec_h];
                    let mut b_o = vec![0.0f32; dec_w * dec_h];
                    let shift = f32::from(1u16 << (cfg_i.bit_depth - 8));
                    let y_off = 16.0 * shift;
                    let y_inv = 1.0 / (219.0 * shift);
                    let c_inv = 1.0 / (224.0 * shift);
                    let c_mid = 128.0 * shift;
                    let (kr, kb) = (0.2126f32, 0.0722f32);
                    let kg = 1.0 - kr - kb;
                    let max_cx = ((dec_w + cfg_i.ss_x) >> cfg_i.ss_x).saturating_sub(1);
                    let max_cy = ((dec_h + cfg_i.ss_y) >> cfg_i.ss_y).saturating_sub(1);
                    for row in 0..dec_h {
                        let cy = (row >> cfg_i.ss_y).min(max_cy);
                        for col in 0..dec_w {
                            let cx = (col >> cfg_i.ss_x).min(max_cx);
                            let yf = (f32::from(py[row * st_y + col]) - y_off) * y_inv;
                            let cb = f32::from(pu[cy * st_uv + cx]) - c_mid;
                            let cr = f32::from(pv[cy * st_uv + cx]) - c_mid;
                            let idx = row * dec_w + col;
                            r_o[idx] = (yf + 2.0 * (1.0 - kr) * c_inv * cr).clamp(0.0, 1.0);
                            g_o[idx] = (yf
                                - (2.0 * kb * (1.0 - kb) / kg) * c_inv * cb
                                - (2.0 * kr * (1.0 - kr) / kg) * c_inv * cr)
                                .clamp(0.0, 1.0);
                            b_o[idx] = (yf + 2.0 * (1.0 - kb) * c_inv * cb).clamp(0.0, 1.0);
                        }
                    }
                    linear_srgb::default::srgb_to_linear_slice(&mut r_o);
                    linear_srgb::default::srgb_to_linear_slice(&mut g_o);
                    linear_srgb::default::srgb_to_linear_slice(&mut b_o);
                    (r_o, g_o, b_o)
                };
                let (rr, rg, rb) = to_lin(sy_i, su_i, sv_i, dec_w, dec_w.div_ceil(1 << cfg_i.ss_x));
                let (dr, dg, db) = to_lin(&dec.y, &dec.u, &dec.v, dec.width, dec.width_uv);
                let mut sum = 0.0f64;
                for i in 0..dec_w * dec_h {
                    let e0 = f64::from(dr[i] - rr[i]);
                    let e1 = f64::from(dg[i] - rg[i]);
                    let e2 = f64::from(db[i] - rb[i]);
                    sum += e0 * e0 + e1 * e1 + e2 * e2;
                }
                sum / ((dec_w * dec_h) as f64)
            };

        let truth_t3 = score_decoded(out_tight.data(), &cfg, &y, &u, &v);
        assert!(
            (out_tight.stats().final_loss.unwrap() - truth_t3).abs() < 1e-9,
            "Tier-3 CDEF+LR final_loss must match decoded output: stats={} decoded={truth_t3}",
            out_tight.stats().final_loss.unwrap()
        );

        let out_cdef_only = encode_key_frame_with_psy(
            KeyFramePlanes::new(&y, &u, &v),
            &cfg,
            &opts,
            PsyRdoRequest::new(
                &PsyRdoConfig::new()
                    .with_rate_weight(0.0)
                    .with_patch_lr_rdo(false),
            )
            .with_patch_metric(&cm),
        )
        .unwrap();
        let truth_cdef = score_decoded(out_cdef_only.data(), &cfg, &y, &u, &v);
        assert!(
            (out_cdef_only.stats().final_loss.unwrap() - truth_cdef).abs() < 1e-9,
            "Tier-3 CDEF-only with active LR must match decoded output: stats={} decoded={truth_cdef}",
            out_cdef_only.stats().final_loss.unwrap()
        );

        let out_t2 = encode_key_frame_with_psy(
            KeyFramePlanes::new(&y, &u, &v),
            &cfg,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new().with_iterations(2).with_rate_weight(0.0))
                .with_primary(&cm),
        )
        .unwrap();
        let truth_t2 = score_decoded(out_t2.data(), &cfg, &y, &u, &v);
        assert!(
            (out_t2.stats().final_loss.unwrap() - truth_t2).abs() < 1e-9,
            "Tier-2 final_loss must match decoded output: stats={} decoded={truth_t2}",
            out_t2.stats().final_loss.unwrap()
        );

        // P1 #4: sb_size_128 = true is refused when a metric is attached (before calling metric).
        let mut cfg128 = cfg;
        cfg128.sb_size_128 = true;
        let sb128_calls_before = warm_calls.load(Ordering::Relaxed);
        let sb128_err = encode_key_frame_with_psy(
            KeyFramePlanes::new(&y, &u, &v),
            &cfg128,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm),
        )
        .unwrap_err();
        assert!(matches!(
            sb128_err.error(),
            PsyRdoError::Encode(KeyFrameError::Unsupported(msg)) if msg.contains("128x128")
        ));
        assert_eq!(warm_calls.load(Ordering::Relaxed), sb128_calls_before);

        // Lossless (cq_level = 0) with attached metric is refused cleanly.
        let mut cfg_lossless = cfg;
        cfg_lossless.cq_level = 0;
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg_lossless,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm),
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(msg) if msg.contains("lossy")
        ));

        // Unlisted CICP transfer (e.g. 9 = Log100) and matrix (e.g. 8 = YCgCo) are refused.
        let mut cfg_bad_tc = cfg;
        cfg_bad_tc.color.transfer_characteristics = 9;
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg_bad_tc,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm),
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(msg) if msg.contains("transfer_characteristics")
        ));
        let mut cfg_bad_mc = cfg;
        cfg_bad_mc.color.matrix_coefficients = 8;
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y, &u, &v),
                &cfg_bad_mc,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm),
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(msg) if msg.contains("matrix_coefficients")
        ));

        // P1 #5: PQ tags DiffuseWhite::BT2408 and scales luminance to 1.0 == 203 nits
        // (10-bit PQ code ~594 -> ~203 nits -> ~1.0, NOT ~0.02!), and HLG / PQ+SrgbU8Packed refuse!
        let (y10, u10, v10) = (
            vec![594u16; w * h],
            vec![512u16; cw * ch],
            vec![512u16; cw * ch],
        );
        let mut cfg_pq = KeyFrameConfig::allintra_speed0(w, h, 10, false, 1, 1, 40);
        cfg_pq.cpu_used = 6;
        cfg_pq.enable_cdef = true;
        cfg_pq.color.color_primaries = 9; // BT.2020
        cfg_pq.color.transfer_characteristics = 16; // PQ
        cfg_pq.color.matrix_coefficients = 9;
        encode_key_frame_with_psy(
            KeyFramePlanes::new(&y10, &u10, &v10),
            &cfg_pq,
            &opts,
            PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm),
        )
        .unwrap();
        let cs = last_cs.lock().unwrap().clone().expect("pq color space");
        assert_eq!(cs.transfer(), Some(Transfer::Linear));
        assert_eq!(
            cs.diffuse_white(),
            Some(DiffuseWhite::BT2408),
            "PQ linearized frame must carry DiffuseWhite::BT2408 so SDR metrics reject it"
        );
        let pq_white = *max_sample.lock().unwrap();
        assert!(
            (0.5..=2.0).contains(&pq_white),
            "PQ 203-nit signal must scale near 1.0 linear (not 0.02), got {pq_white}"
        );

        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y10, &u10, &v10),
                &cfg_pq,
                &opts,
                PsyRdoRequest::new(
                    &PsyRdoConfig::new().with_recon_format(PsyReconFormat::SrgbU8Packed)
                )
                .with_patch_metric(&cm),
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(_)
        ));

        let mut cfg_hlg = cfg_pq;
        cfg_hlg.color.transfer_characteristics = 18;
        assert!(matches!(
            encode_key_frame_with_psy(
                KeyFramePlanes::new(&y10, &u10, &v10),
                &cfg_hlg,
                &opts,
                PsyRdoRequest::new(&PsyRdoConfig::new()).with_patch_metric(&cm),
            )
            .unwrap_err()
            .error(),
            PsyRdoError::InvalidConfig(_)
        ));
    }
}
