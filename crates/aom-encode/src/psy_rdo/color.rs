//! YUV-to-RGB conversion helpers for perceptual metric evaluation.

use linear_srgb::default::srgb_to_linear;
use zenpixels::{
    ColorSpace, PixelFormat, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView, Primaries,
    SampleLayout, SampleType, SignalRange, Transfer,
};
use zenpsy_api::FrameView;

use super::config::PsyReconFormat;
use crate::key_frame::ColorDescription;

pub(super) enum RgbMetricBuf {
    LinearPlanar([Vec<f32>; 3]),
    LinearPacked(Vec<f32>, PixelFormat),
    SrgbU8Packed(Vec<u8>, PixelFormat),
}

impl RgbMetricBuf {
    pub(super) fn as_frame_view<'a>(&'a self, w: u32, h: u32, cs: &'a ColorSpace) -> FrameView<'a> {
        match self {
            Self::LinearPlanar([r, g, b]) => {
                let pr = PlaneView::from_samples(
                    r,
                    w,
                    h,
                    PlaneFormat::new(PlaneRole::R, SampleType::F32),
                )
                .expect("valid R plane");
                let pg = PlaneView::from_samples(
                    g,
                    w,
                    h,
                    PlaneFormat::new(PlaneRole::G, SampleType::F32),
                )
                .expect("valid G plane");
                let pb = PlaneView::from_samples(
                    b,
                    w,
                    h,
                    PlaneFormat::new(PlaneRole::B, SampleType::F32),
                )
                .expect("valid B plane");
                FrameView::from(
                    PlanarView::new(w, h, &[pr, pg, pb])
                        .expect("valid planar view")
                        .with_color_ref(cs)
                        .with_range_override(SignalRange::Full),
                )
            }
            Self::LinearPacked(buf, fmt) => {
                let bytes = bytemuck::cast_slice(buf);
                FrameView::from(
                    PixelView::from_bytes(bytes, w, h, fmt).expect("valid linear packed view"),
                )
            }
            Self::SrgbU8Packed(buf, fmt) => {
                FrameView::from(PixelView::from_bytes(buf, w, h, fmt).expect("valid srgb u8 view"))
            }
        }
    }
}

pub(super) fn color_space_for(color: ColorDescription, fmt: PsyReconFormat) -> ColorSpace {
    let primaries = match color.color_primaries {
        9 => Primaries::Bt2020,
        12 => Primaries::DisplayP3,
        _ => Primaries::Bt709,
    };
    let transfer = match fmt {
        PsyReconFormat::LinearRgbF32Planar | PsyReconFormat::LinearRgbF32Packed => Transfer::Linear,
        PsyReconFormat::SrgbU8Packed => Transfer::Srgb,
    };
    ColorSpace::rgb_full(primaries, transfer)
}

#[inline]
fn yuv_matrix(color: ColorDescription) -> (f32, f32) {
    match color.matrix_coefficients {
        5 | 6 => (0.299, 0.114), // BT.601
        9 => (0.2627, 0.0593),   // BT.2020 NCL
        _ => (0.2126, 0.0722),   // BT.709 (default)
    }
}

#[inline]
fn yuv_to_srgb_f32(
    y: u16,
    u: u16,
    v: u16,
    bd: u8,
    full_range: bool,
    kr: f32,
    kb: f32,
) -> (f32, f32, f32) {
    let shift = f32::from(1u16 << (bd - 8));
    let peak = f32::from((1u16 << bd) - 1);
    let (yf, cb, cr) = if full_range {
        (
            f32::from(y) / peak,
            (f32::from(u) - 128.0 * shift) / peak,
            (f32::from(v) - 128.0 * shift) / peak,
        )
    } else {
        (
            (f32::from(y) - 16.0 * shift) / (219.0 * shift),
            (f32::from(u) - 128.0 * shift) / (224.0 * shift),
            (f32::from(v) - 128.0 * shift) / (224.0 * shift),
        )
    };
    let kg = 1.0 - kr - kb;
    let r = (yf + 2.0 * (1.0 - kr) * cr).clamp(0.0, 1.0);
    let g = (yf - (2.0 * kb * (1.0 - kb) / kg) * cb - (2.0 * kr * (1.0 - kr) / kg) * cr)
        .clamp(0.0, 1.0);
    let b = (yf + 2.0 * (1.0 - kb) * cb).clamp(0.0, 1.0);
    (r, g, b)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn yuv_planes_to_rgb_buf(
    y_plane: &[u16],
    u_plane: &[u16],
    v_plane: &[u16],
    stride_y: usize,
    stride_uv: usize,
    w: usize,
    h: usize,
    ss_x: usize,
    ss_y: usize,
    monochrome: bool,
    bd: u8,
    color: ColorDescription,
    fmt: PsyReconFormat,
) -> RgbMetricBuf {
    let n = w * h;
    let (kr, kb) = yuv_matrix(color);
    let mid = 128u16 << (bd - 8);
    let cw = (w + ss_x) >> ss_x;
    let ch = (h + ss_y) >> ss_y;

    match fmt {
        PsyReconFormat::LinearRgbF32Planar => {
            let mut r_out = vec![0.0f32; n];
            let mut g_out = vec![0.0f32; n];
            let mut b_out = vec![0.0f32; n];
            for row in 0..h {
                let cy = (row >> ss_y).min(ch.saturating_sub(1));
                for col in 0..w {
                    let yv = y_plane[row * stride_y + col];
                    let (uv, vv) = if monochrome {
                        (mid, mid)
                    } else {
                        let cx = (col >> ss_x).min(cw.saturating_sub(1));
                        let ci = cy * stride_uv + cx;
                        (u_plane[ci], v_plane[ci])
                    };
                    let (rs, gs, bs) = yuv_to_srgb_f32(yv, uv, vv, bd, color.full_range, kr, kb);
                    let oi = row * w + col;
                    r_out[oi] = srgb_to_linear(rs);
                    g_out[oi] = srgb_to_linear(gs);
                    b_out[oi] = srgb_to_linear(bs);
                }
            }
            RgbMetricBuf::LinearPlanar([r_out, g_out, b_out])
        }
        PsyReconFormat::LinearRgbF32Packed => {
            let mut out = vec![0.0f32; n * 3];
            for row in 0..h {
                let cy = (row >> ss_y).min(ch.saturating_sub(1));
                for col in 0..w {
                    let yv = y_plane[row * stride_y + col];
                    let (uv, vv) = if monochrome {
                        (mid, mid)
                    } else {
                        let cx = (col >> ss_x).min(cw.saturating_sub(1));
                        let ci = cy * stride_uv + cx;
                        (u_plane[ci], v_plane[ci])
                    };
                    let (rs, gs, bs) = yuv_to_srgb_f32(yv, uv, vv, bd, color.full_range, kr, kb);
                    let oi = (row * w + col) * 3;
                    out[oi] = srgb_to_linear(rs);
                    out[oi + 1] = srgb_to_linear(gs);
                    out[oi + 2] = srgb_to_linear(bs);
                }
            }
            RgbMetricBuf::LinearPacked(
                out,
                PixelFormat::new_const(
                    SampleLayout::RGBF32,
                    color_space_for(color, PsyReconFormat::LinearRgbF32Packed),
                ),
            )
        }
        PsyReconFormat::SrgbU8Packed => {
            let mut out = vec![0u8; n * 3];
            for row in 0..h {
                let cy = (row >> ss_y).min(ch.saturating_sub(1));
                for col in 0..w {
                    let yv = y_plane[row * stride_y + col];
                    let (uv, vv) = if monochrome {
                        (mid, mid)
                    } else {
                        let cx = (col >> ss_x).min(cw.saturating_sub(1));
                        let ci = cy * stride_uv + cx;
                        (u_plane[ci], v_plane[ci])
                    };
                    let (rs, gs, bs) = yuv_to_srgb_f32(yv, uv, vv, bd, color.full_range, kr, kb);
                    let oi = (row * w + col) * 3;
                    out[oi] = (rs * 255.0).round() as u8;
                    out[oi + 1] = (gs * 255.0).round() as u8;
                    out[oi + 2] = (bs * 255.0).round() as u8;
                }
            }
            RgbMetricBuf::SrgbU8Packed(
                out,
                PixelFormat::new_const(
                    SampleLayout::RGB8,
                    color_space_for(color, PsyReconFormat::SrgbU8Packed),
                ),
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn patch_yuv_to_rgb_buf(
    patch_y: &[u16],
    patch_stride: usize,
    frame_u: &[u16],
    frame_v: &[u16],
    frame_uv_stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    ss_x: usize,
    ss_y: usize,
    monochrome: bool,
    bd: u8,
    color: ColorDescription,
    fmt: PsyReconFormat,
) -> RgbMetricBuf {
    let n = bw * bh;
    let (kr, kb) = yuv_matrix(color);
    let mid = 128u16 << (bd - 8);
    match fmt {
        PsyReconFormat::LinearRgbF32Planar => {
            let mut r_out = vec![0.0f32; n];
            let mut g_out = vec![0.0f32; n];
            let mut b_out = vec![0.0f32; n];
            for r in 0..bh {
                let cy = (y0 + r) >> ss_y;
                for c in 0..bw {
                    let yv = patch_y[r * patch_stride + c];
                    let (uv, vv) = if monochrome {
                        (mid, mid)
                    } else {
                        let cx = (x0 + c) >> ss_x;
                        let ci = cy * frame_uv_stride + cx;
                        (frame_u[ci], frame_v[ci])
                    };
                    let (rs, gs, bs) = yuv_to_srgb_f32(yv, uv, vv, bd, color.full_range, kr, kb);
                    let oi = r * bw + c;
                    r_out[oi] = srgb_to_linear(rs);
                    g_out[oi] = srgb_to_linear(gs);
                    b_out[oi] = srgb_to_linear(bs);
                }
            }
            RgbMetricBuf::LinearPlanar([r_out, g_out, b_out])
        }
        PsyReconFormat::LinearRgbF32Packed => {
            let mut out = vec![0.0f32; n * 3];
            for r in 0..bh {
                let cy = (y0 + r) >> ss_y;
                for c in 0..bw {
                    let yv = patch_y[r * patch_stride + c];
                    let (uv, vv) = if monochrome {
                        (mid, mid)
                    } else {
                        let cx = (x0 + c) >> ss_x;
                        let ci = cy * frame_uv_stride + cx;
                        (frame_u[ci], frame_v[ci])
                    };
                    let (rs, gs, bs) = yuv_to_srgb_f32(yv, uv, vv, bd, color.full_range, kr, kb);
                    let oi = (r * bw + c) * 3;
                    out[oi] = srgb_to_linear(rs);
                    out[oi + 1] = srgb_to_linear(gs);
                    out[oi + 2] = srgb_to_linear(bs);
                }
            }
            RgbMetricBuf::LinearPacked(
                out,
                PixelFormat::new_const(
                    SampleLayout::RGBF32,
                    color_space_for(color, PsyReconFormat::LinearRgbF32Packed),
                ),
            )
        }
        PsyReconFormat::SrgbU8Packed => {
            let mut out = vec![0u8; n * 3];
            for r in 0..bh {
                let cy = (y0 + r) >> ss_y;
                for c in 0..bw {
                    let yv = patch_y[r * patch_stride + c];
                    let (uv, vv) = if monochrome {
                        (mid, mid)
                    } else {
                        let cx = (x0 + c) >> ss_x;
                        let ci = cy * frame_uv_stride + cx;
                        (frame_u[ci], frame_v[ci])
                    };
                    let (rs, gs, bs) = yuv_to_srgb_f32(yv, uv, vv, bd, color.full_range, kr, kb);
                    let oi = (r * bw + c) * 3;
                    out[oi] = (rs * 255.0).round() as u8;
                    out[oi + 1] = (gs * 255.0).round() as u8;
                    out[oi + 2] = (bs * 255.0).round() as u8;
                }
            }
            RgbMetricBuf::SrgbU8Packed(
                out,
                PixelFormat::new_const(
                    SampleLayout::RGB8,
                    color_space_for(color, PsyReconFormat::SrgbU8Packed),
                ),
            )
        }
    }
}
