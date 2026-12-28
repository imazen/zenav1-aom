//! Zero-allocation reusable YUV-to-RGB conversion with SIMD transfer functions
//! (`linear-srgb`) for perceptual metric evaluation.

use zenpixels::{
    ColorSpace, PixelFormat, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView, Primaries,
    SampleLayout, SampleType, SignalRange, Transfer,
};
use zenpsy_api::{FrameView, InputFormatPreference};

use super::config::PsyReconFormat;
use crate::key_frame::ColorDescription;

/// Resolve [`PsyReconFormat::Auto`] using `pref` (`Metric::preferred_input_format`),
/// honoring `SrgbU8Packed` only on 8-bit SDR BT.709 color inputs and avoiding
/// truncation on 10-/12-bit, HDR (PQ/HLG), wide-gamut, or monochrome inputs.
pub(super) fn resolve_recon_format(
    configured: PsyReconFormat,
    pref: InputFormatPreference,
    bit_depth: u8,
    color: ColorDescription,
    monochrome: bool,
) -> PsyReconFormat {
    if configured != PsyReconFormat::Auto {
        return configured;
    }
    let is_sdr_bt709_8bit_color = bit_depth <= 8
        && !monochrome
        && color.color_primaries == 1
        && !matches!(color.transfer_characteristics, 16 | 18);
    if !is_sdr_bt709_8bit_color {
        return match pref {
            InputFormatPreference::LinearRgbF32Packed => PsyReconFormat::LinearRgbF32Packed,
            _ => PsyReconFormat::LinearRgbF32Planar,
        };
    }
    match pref {
        InputFormatPreference::SrgbU8Packed => PsyReconFormat::SrgbU8Packed,
        InputFormatPreference::LinearRgbF32Packed => PsyReconFormat::LinearRgbF32Packed,
        _ => PsyReconFormat::LinearRgbF32Planar,
    }
}

/// Apply SIMD-accelerated EOTF in place over a contiguous slice of nonlinear
/// `[0.0, 1.0]` samples honoring CICP `transfer_characteristics`.
///
/// For PQ (CICP 16), scales ST 2084 peak-normalized output (`1.0 == 10,000 cd/m²`)
/// to BT.2408 diffuse-white-normalized linear light (`1.0 == 203 cd/m²`) so the
/// sample scale matches [`zenpixels::DiffuseWhite::BT2408`].
fn apply_eotf_slice(values: &mut [f32], transfer: u32) {
    match transfer {
        8 => {} // Linear: no-op
        1 | 6 | 14 | 15 => linear_srgb::default::bt709_to_linear_slice(values),
        4 => linear_srgb::default::gamma_to_linear_slice(values, 2.2),
        5 => linear_srgb::default::gamma_to_linear_slice(values, 2.8),
        16 => {
            linear_srgb::default::pq_to_linear_slice(values);
            const PQ_TO_BT2408: f32 = 10_000.0 / 203.0;
            for v in values.iter_mut() {
                *v *= PQ_TO_BT2408;
            }
        }
        _ => linear_srgb::default::srgb_to_linear_slice(values),
    }
}

pub(super) fn color_space_for(color: ColorDescription, fmt: PsyReconFormat) -> ColorSpace {
    let primaries = u8::try_from(color.color_primaries)
        .ok()
        .and_then(Primaries::from_cicp)
        .unwrap_or(Primaries::Unknown);
    let transfer = match fmt {
        PsyReconFormat::SrgbU8Packed => Transfer::Srgb,
        PsyReconFormat::Auto
        | PsyReconFormat::LinearRgbF32Planar
        | PsyReconFormat::LinearRgbF32Packed => Transfer::Linear,
    };
    let cs = ColorSpace::rgb_full(primaries, transfer);
    if color.transfer_characteristics == 16 && transfer == Transfer::Linear {
        cs.with_diffuse_white(zenpixels::DiffuseWhite::BT2408)
    } else {
        cs
    }
}

#[derive(Clone, Copy)]
struct YuvCoeffs {
    y_off: f32,
    y_inv_span: f32,
    c_mid: f32,
    cr_to_r: f32,
    cb_to_g: f32,
    cr_to_g: f32,
    cb_to_b: f32,
    is_identity: bool,
}

impl YuvCoeffs {
    #[inline]
    fn from_desc(bd: u8, color: ColorDescription) -> Self {
        let shift = f32::from(1u16 << (bd - 8));
        let peak = f32::from((1u16 << bd) - 1);
        let (y_off, y_inv_span, c_inv_span) = if color.full_range {
            (0.0f32, 1.0 / peak, 1.0 / peak)
        } else {
            (16.0 * shift, 1.0 / (219.0 * shift), 1.0 / (224.0 * shift))
        };
        let c_mid = 128.0 * shift;
        let (kr, kb) = match color.matrix_coefficients {
            5 | 6 => (0.299f32, 0.114f32),    // BT.601
            7 => (0.212f32, 0.087f32),        // SMPTE 240M
            9 | 10 => (0.2627f32, 0.0593f32), // BT.2020
            _ => (0.2126f32, 0.0722f32),      // BT.709 (default)
        };
        let kg = 1.0 - kr - kb;
        Self {
            y_off,
            y_inv_span,
            c_mid,
            cr_to_r: 2.0 * (1.0 - kr) * c_inv_span,
            cb_to_g: -(2.0 * kb * (1.0 - kb) / kg) * c_inv_span,
            cr_to_g: -(2.0 * kr * (1.0 - kr) / kg) * c_inv_span,
            cb_to_b: 2.0 * (1.0 - kb) * c_inv_span,
            is_identity: color.matrix_coefficients == 0,
        }
    }

    #[inline(always)]
    fn to_rgb(self, y: u16, u: u16, v: u16) -> (f32, f32, f32) {
        if self.is_identity {
            // AV1 MC_IDENTITY stores G in plane 0, B in plane 1, R in plane 2.
            let g = ((f32::from(y) - self.y_off) * self.y_inv_span).clamp(0.0, 1.0);
            let b = ((f32::from(u) - self.y_off) * self.y_inv_span).clamp(0.0, 1.0);
            let r = ((f32::from(v) - self.y_off) * self.y_inv_span).clamp(0.0, 1.0);
            return (r, g, b);
        }
        let yf = (f32::from(y) - self.y_off) * self.y_inv_span;
        let cb = f32::from(u) - self.c_mid;
        let cr = f32::from(v) - self.c_mid;
        let r = (yf + self.cr_to_r * cr).clamp(0.0, 1.0);
        let g = (yf + self.cb_to_g * cb + self.cr_to_g * cr).clamp(0.0, 1.0);
        let b = (yf + self.cb_to_b * cb).clamp(0.0, 1.0);
        (r, g, b)
    }
}

enum RgbStorage {
    LinearPlanar([Vec<f32>; 3]),
    LinearPacked(Vec<f32>, PixelFormat),
    SrgbU8Packed(Vec<u8>, PixelFormat),
}

/// Reusable RGB conversion buffer (zero per-iteration / per-probe allocations).
pub(super) struct RgbMetricBuf {
    width: usize,
    height: usize,
    color_space: ColorSpace,
    storage: RgbStorage,
    /// Scratch buffer for non-sRGB transfer -> linear -> sRGB u8 conversion.
    srgb_scratch: Vec<f32>,
}

impl RgbMetricBuf {
    pub(super) fn new(w: usize, h: usize, color: ColorDescription, fmt: PsyReconFormat) -> Self {
        let n = w.saturating_mul(h);
        let color_space = color_space_for(color, fmt);
        let storage = match fmt {
            PsyReconFormat::LinearRgbF32Packed => RgbStorage::LinearPacked(
                vec![0.0f32; n * 3],
                PixelFormat::new_const(SampleLayout::RGBF32, color_space.clone()),
            ),
            PsyReconFormat::SrgbU8Packed => RgbStorage::SrgbU8Packed(
                vec![0u8; n * 3],
                PixelFormat::new_const(SampleLayout::RGB8, color_space.clone()),
            ),
            PsyReconFormat::Auto | PsyReconFormat::LinearRgbF32Planar => {
                RgbStorage::LinearPlanar([vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]])
            }
        };
        let needs_srgb_scratch = matches!(fmt, PsyReconFormat::SrgbU8Packed)
            && !matches!(color.transfer_characteristics, 13 | 2);
        let srgb_scratch = if needs_srgb_scratch {
            Vec::with_capacity(n * 3)
        } else {
            Vec::new()
        };
        Self {
            width: w,
            height: h,
            color_space,
            storage,
            srgb_scratch,
        }
    }

    pub(super) fn as_frame_view(&self) -> FrameView<'_> {
        let w = self.width as u32;
        let h = self.height as u32;
        let n = self.width * self.height;
        match &self.storage {
            RgbStorage::LinearPlanar([r, g, b]) => {
                let pr = PlaneView::from_samples(
                    &r[..n],
                    w,
                    h,
                    PlaneFormat::new(PlaneRole::R, SampleType::F32),
                )
                .expect("valid R plane");
                let pg = PlaneView::from_samples(
                    &g[..n],
                    w,
                    h,
                    PlaneFormat::new(PlaneRole::G, SampleType::F32),
                )
                .expect("valid G plane");
                let pb = PlaneView::from_samples(
                    &b[..n],
                    w,
                    h,
                    PlaneFormat::new(PlaneRole::B, SampleType::F32),
                )
                .expect("valid B plane");
                FrameView::from(
                    PlanarView::new(w, h, &[pr, pg, pb])
                        .expect("valid planar view")
                        .with_color_ref(&self.color_space)
                        .with_range_override(SignalRange::Full),
                )
            }
            RgbStorage::LinearPacked(buf, fmt) => {
                let bytes = bytemuck::cast_slice(&buf[..n * 3]);
                FrameView::from(
                    PixelView::from_bytes(bytes, w, h, fmt).expect("valid linear packed view"),
                )
            }
            RgbStorage::SrgbU8Packed(buf, fmt) => FrameView::from(
                PixelView::from_bytes(&buf[..n * 3], w, h, fmt).expect("valid srgb u8 view"),
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill_from_yuv_planes(
        &mut self,
        y_plane: &[u16],
        u_plane: &[u16],
        v_plane: &[u16],
        stride_y: usize,
        stride_u: usize,
        stride_v: usize,
        w: usize,
        h: usize,
        ss_x: usize,
        ss_y: usize,
        monochrome: bool,
        bd: u8,
        color: ColorDescription,
    ) {
        self.fill_from_yuv_patch(
            y_plane, stride_y, u_plane, v_plane, stride_u, stride_v, false, 0, 0, w, h, w, h, ss_x,
            ss_y, monochrome, bd, color,
        );
    }

    /// Convert a `[x0..x0+bw, y0..y0+bh]` YUV patch into `self` in place with
    /// zero heap allocation once capacity is warmed, applying bulk SIMD EOTF.
    ///
    /// When `uv_is_patch_local` is `true`, `u_plane`/`v_plane` are indexed at
    /// `(r >> ss_y) * stride_{u,v} + (c >> ss_x)` (patch-relative CDEF chroma);
    /// otherwise they are indexed into the full frame at
    /// `((y0 + r) >> ss_y) * stride_{u,v} + ((x0 + c) >> ss_x)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill_from_yuv_patch(
        &mut self,
        patch_y: &[u16],
        stride_y: usize,
        u_plane: &[u16],
        v_plane: &[u16],
        stride_u: usize,
        stride_v: usize,
        uv_is_patch_local: bool,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        frame_w: usize,
        frame_h: usize,
        ss_x: usize,
        ss_y: usize,
        monochrome: bool,
        bd: u8,
        color: ColorDescription,
    ) {
        self.width = bw;
        self.height = bh;
        let n = bw * bh;
        let coeffs = YuvCoeffs::from_desc(bd, color);
        let mid = 128u16 << (bd - 8);
        let max_cx = ((frame_w + ss_x) >> ss_x).saturating_sub(1);
        let max_cy = ((frame_h + ss_y) >> ss_y).saturating_sub(1);
        let transfer = color.transfer_characteristics;

        match &mut self.storage {
            RgbStorage::LinearPlanar([r_out, g_out, b_out]) => {
                if r_out.len() < n {
                    r_out.resize(n, 0.0);
                    g_out.resize(n, 0.0);
                    b_out.resize(n, 0.0);
                }
                let r_sl = &mut r_out[..n];
                let g_sl = &mut g_out[..n];
                let b_sl = &mut b_out[..n];
                for r in 0..bh {
                    let y_row = &patch_y[r * stride_y..r * stride_y + bw];
                    let cy = if uv_is_patch_local {
                        r >> ss_y
                    } else {
                        ((y0 + r) >> ss_y).min(max_cy)
                    };
                    let u_row = if monochrome {
                        &[][..]
                    } else {
                        &u_plane[cy * stride_u..]
                    };
                    let v_row = if monochrome {
                        &[][..]
                    } else {
                        &v_plane[cy * stride_v..]
                    };
                    let row_off = r * bw;
                    for c in 0..bw {
                        let (uv, vv) = if monochrome {
                            (mid, mid)
                        } else {
                            let cx = if uv_is_patch_local {
                                c >> ss_x
                            } else {
                                ((x0 + c) >> ss_x).min(max_cx)
                            };
                            (u_row[cx], v_row[cx])
                        };
                        let (rs, gs, bs) = coeffs.to_rgb(y_row[c], uv, vv);
                        r_sl[row_off + c] = rs;
                        g_sl[row_off + c] = gs;
                        b_sl[row_off + c] = bs;
                    }
                }
                apply_eotf_slice(r_sl, transfer);
                apply_eotf_slice(g_sl, transfer);
                apply_eotf_slice(b_sl, transfer);
            }
            RgbStorage::LinearPacked(out, _) => {
                if out.len() < n * 3 {
                    out.resize(n * 3, 0.0);
                }
                let sl = &mut out[..n * 3];
                for r in 0..bh {
                    let y_row = &patch_y[r * stride_y..r * stride_y + bw];
                    let cy = if uv_is_patch_local {
                        r >> ss_y
                    } else {
                        ((y0 + r) >> ss_y).min(max_cy)
                    };
                    let u_row = if monochrome {
                        &[][..]
                    } else {
                        &u_plane[cy * stride_u..]
                    };
                    let v_row = if monochrome {
                        &[][..]
                    } else {
                        &v_plane[cy * stride_v..]
                    };
                    let row_off = r * bw * 3;
                    for c in 0..bw {
                        let (uv, vv) = if monochrome {
                            (mid, mid)
                        } else {
                            let cx = if uv_is_patch_local {
                                c >> ss_x
                            } else {
                                ((x0 + c) >> ss_x).min(max_cx)
                            };
                            (u_row[cx], v_row[cx])
                        };
                        let (rs, gs, bs) = coeffs.to_rgb(y_row[c], uv, vv);
                        let oi = row_off + c * 3;
                        sl[oi] = rs;
                        sl[oi + 1] = gs;
                        sl[oi + 2] = bs;
                    }
                }
                apply_eotf_slice(sl, transfer);
            }
            RgbStorage::SrgbU8Packed(out, _) => {
                if out.len() < n * 3 {
                    out.resize(n * 3, 0);
                }
                let sl = &mut out[..n * 3];
                let direct_srgb = matches!(transfer, 13 | 2);
                if direct_srgb {
                    for r in 0..bh {
                        let y_row = &patch_y[r * stride_y..r * stride_y + bw];
                        let cy = if uv_is_patch_local {
                            r >> ss_y
                        } else {
                            ((y0 + r) >> ss_y).min(max_cy)
                        };
                        let u_row = if monochrome {
                            &[][..]
                        } else {
                            &u_plane[cy * stride_u..]
                        };
                        let v_row = if monochrome {
                            &[][..]
                        } else {
                            &v_plane[cy * stride_v..]
                        };
                        let row_off = r * bw * 3;
                        for c in 0..bw {
                            let (uv, vv) = if monochrome {
                                (mid, mid)
                            } else {
                                let cx = if uv_is_patch_local {
                                    c >> ss_x
                                } else {
                                    ((x0 + c) >> ss_x).min(max_cx)
                                };
                                (u_row[cx], v_row[cx])
                            };
                            let (rs, gs, bs) = coeffs.to_rgb(y_row[c], uv, vv);
                            let oi = row_off + c * 3;
                            sl[oi] = (rs * 255.0 + 0.5) as u8;
                            sl[oi + 1] = (gs * 255.0 + 0.5) as u8;
                            sl[oi + 2] = (bs * 255.0 + 0.5) as u8;
                        }
                    }
                } else {
                    if self.srgb_scratch.len() < n * 3 {
                        self.srgb_scratch.resize(n * 3, 0.0);
                    }
                    let fsl = &mut self.srgb_scratch[..n * 3];
                    for r in 0..bh {
                        let y_row = &patch_y[r * stride_y..r * stride_y + bw];
                        let cy = if uv_is_patch_local {
                            r >> ss_y
                        } else {
                            ((y0 + r) >> ss_y).min(max_cy)
                        };
                        let u_row = if monochrome {
                            &[][..]
                        } else {
                            &u_plane[cy * stride_u..]
                        };
                        let v_row = if monochrome {
                            &[][..]
                        } else {
                            &v_plane[cy * stride_v..]
                        };
                        let row_off = r * bw * 3;
                        for c in 0..bw {
                            let (uv, vv) = if monochrome {
                                (mid, mid)
                            } else {
                                let cx = if uv_is_patch_local {
                                    c >> ss_x
                                } else {
                                    ((x0 + c) >> ss_x).min(max_cx)
                                };
                                (u_row[cx], v_row[cx])
                            };
                            let (rs, gs, bs) = coeffs.to_rgb(y_row[c], uv, vv);
                            let oi = row_off + c * 3;
                            fsl[oi] = rs;
                            fsl[oi + 1] = gs;
                            fsl[oi + 2] = bs;
                        }
                    }
                    apply_eotf_slice(fsl, transfer);
                    linear_srgb::default::linear_to_srgb_u8_slice(fsl, sl);
                }
            }
        }
    }
}
