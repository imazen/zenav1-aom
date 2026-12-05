//! High-bit-depth single-reference motion-compensation convolution — port of
//! libaom v3.14.1's `av1_highbd_convolve_{x,y,2d}_sr_c`
//! (`av1/common/convolve.c:689/717/737`).
//!
//! These are the 10/12-bit twins of the parent module's lowbd
//! `convolve_{x,y,2d}_sr`. The port stores highbd planes as `u16`, so the
//! signatures take `&[u16]` on both sides.
//!
//! Three shape differences from the lowbd kernels, all faithful to C:
//!
//! * `av1_highbd_convolve_y_sr_c` takes **no `ConvolveParams`** — its rounding
//!   is the fixed `FILTER_BITS`, with no `round_0`/`round_1` to vary.
//! * The 2-D kernel's `offset_bits` and the horizontal pass's pre-bias both
//!   scale with `bd`, so the intermediate is *not* the lowbd one widened.
//! * The horizontal intermediate is still `int16_t`, so it truncates at 16 bits
//!   even at bd 12.
//!
//! # Differential coverage
//! `tests/compound_convolve_diff.rs`, tier 1 against the real exported C.

use super::{rpo2, FILTER_BITS};

#[inline]
fn clip_pixel_highbd(v: i32, bd: u32) -> u16 {
    v.clamp(0, (1i32 << bd) - 1) as u16
}

/// `av1_highbd_convolve_x_sr_c` (convolve.c:689).
///
/// `src_off` is the interior origin; the reference needs `taps/2 - 1` samples
/// of border to the left and `taps/2` to the right. `x_filter` is the
/// already-subpel-selected kernel row.
#[allow(clippy::too_many_arguments)]
pub fn highbd_convolve_x_sr(
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    w: usize,
    h: usize,
    x_filter: &[i16],
    round_0: i32,
    bd: u32,
) {
    let fo_horiz = x_filter.len() / 2 - 1;
    let bits = FILTER_BITS - round_0;
    for y in 0..h {
        for x in 0..w {
            let base =
                src_off as isize + (y * src_stride) as isize + x as isize - fo_horiz as isize;
            let mut res = 0i32;
            for (k, f) in x_filter.iter().enumerate() {
                res += i32::from(*f) * i32::from(src[(base + k as isize) as usize]);
            }
            res = rpo2(res, round_0);
            dst[y * dst_stride + x] = clip_pixel_highbd(rpo2(res, bits), bd);
        }
    }
}

/// `av1_highbd_convolve_y_sr_c` (convolve.c:717).
///
/// Takes no `ConvolveParams` in C: the rounding is exactly `FILTER_BITS`.
#[allow(clippy::too_many_arguments)]
pub fn highbd_convolve_y_sr(
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    w: usize,
    h: usize,
    y_filter: &[i16],
    bd: u32,
) {
    let fo_vert = y_filter.len() / 2 - 1;
    for y in 0..h {
        for x in 0..w {
            let base = src_off as isize
                + ((y as isize - fo_vert as isize) * src_stride as isize)
                + x as isize;
            let mut res = 0i32;
            for (k, f) in y_filter.iter().enumerate() {
                res += i32::from(*f) * i32::from(src[(base + (k * src_stride) as isize) as usize]);
            }
            dst[y * dst_stride + x] = clip_pixel_highbd(rpo2(res, FILTER_BITS), bd);
        }
    }
}

/// `av1_highbd_convolve_2d_sr_c` (convolve.c:737).
#[allow(clippy::too_many_arguments)]
pub fn highbd_convolve_2d_sr(
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    w: usize,
    h: usize,
    x_filter: &[i16],
    y_filter: &[i16],
    round_0: i32,
    round_1: i32,
    bd: u32,
) {
    if w == 0 || h == 0 {
        return;
    }
    let _ = crate::dispatch::scalar_forced();
    highbd_convolve_2d_rows(
        src, src_off, src_stride, dst, dst_stride, w, h, x_filter, y_filter, round_0, round_1, bd,
    );
}

#[archmage::autoversion]
#[allow(clippy::too_many_arguments)]
fn highbd_convolve_2d_rows(
    src: &[u16],
    src_off: usize,
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    w: usize,
    h: usize,
    x_filter: &[i16],
    y_filter: &[i16],
    round_0: i32,
    round_1: i32,
    bd: u32,
) {
    let taps_x = x_filter.len();
    let taps_y = y_filter.len();
    let im_h = h + taps_y - 1;
    let fo_vert = taps_y / 2 - 1;
    let fo_horiz = taps_x / 2 - 1;
    let bits = FILTER_BITS * 2 - round_0 - round_1;

    let mut im = vec![0i16; im_h * w];
    let mut block_row = [0; 128];
    let mut wide_row;
    let acc = if let Some(row) = block_row.get_mut(..w) {
        row
    } else {
        wide_row = vec![0; w];
        wide_row.as_mut_slice()
    };
    let src_horiz = src_off - fo_vert * src_stride - fo_horiz;

    // Visit each tap in the original order, accumulating adjacent outputs
    // together so both source loads and intermediate stores are contiguous.
    for (y, row) in im.chunks_exact_mut(w).enumerate() {
        let base = src_horiz + y * src_stride;
        acc.fill(1 << (bd as i32 + FILTER_BITS - 1));
        for (k, &f) in x_filter.iter().enumerate().filter(|&(_, &f)| f != 0) {
            let source = &src[base + k..][..w];
            for (sum, &pixel) in acc.iter_mut().zip(source) {
                *sum += i32::from(f) * i32::from(pixel);
            }
        }
        for (pixel, &sum) in row.iter_mut().zip(acc.iter()) {
            *pixel = rpo2(sum, round_0) as i16;
        }
    }

    let offset_bits = bd as i32 + 2 * FILTER_BITS - round_0;
    let round_offset = (1i32 << (offset_bits - round_1)) + (1i32 << (offset_bits - round_1 - 1));
    for y in 0..h {
        acc.fill(1 << offset_bits);
        for (k, &f) in y_filter.iter().enumerate().filter(|&(_, &f)| f != 0) {
            let source = &im[(y + k) * w..][..w];
            for (sum, &pixel) in acc.iter_mut().zip(source) {
                *sum += i32::from(f) * i32::from(pixel);
            }
        }
        let row = &mut dst[y * dst_stride..][..w];
        for (pixel, &sum) in row.iter_mut().zip(acc.iter()) {
            let res = rpo2(sum, round_1) - round_offset;
            *pixel = clip_pixel_highbd(rpo2(res, bits), bd);
        }
    }
}
