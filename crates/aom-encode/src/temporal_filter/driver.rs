use super::{
    NOISE_ESTIMATION_EDGE_THRESHOLD, NUM_16X16, TF_BLOCK_DIM, TfFilterParams, TfPlane, TfPlaneMut,
    apply_temporal_filter, estimate_noise_level, tf_apply_temporal_filter_self,
    tf_determine_block_partition, tf_normalize_filtered_frame,
};
use crate::inter_frame::RefFrame;
use crate::inter_me::SubpelResult;
use crate::inter_partition::InterPartitionModel;
use crate::key_frame::KeyFrameConfig;
use crate::rd::av1_convert_qindex_to_q;

#[derive(Clone, Copy)]
pub(crate) struct FilterMotionConfig {
    pub(crate) bit_depth: u8,
    pub(crate) q_factor: i32,
    pub(crate) border: i32,
    pub(crate) sharpness: i32,
}

// MULTITAP_SHARP2, the encoder's temporal-filter predictor (filter.h).
const SHARP_12: [[i16; 12]; 16] = [
    [0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0],
    [0, 1, -2, 3, -7, 127, 8, -4, 2, -1, 1, 0],
    [-1, 2, -3, 6, -13, 124, 18, -8, 4, -2, 2, -1],
    [-1, 3, -4, 8, -18, 120, 28, -12, 7, -4, 2, -1],
    [-1, 3, -6, 10, -21, 115, 38, -15, 8, -5, 3, -1],
    [-2, 4, -6, 12, -24, 108, 49, -18, 10, -6, 3, -2],
    [-2, 4, -7, 13, -25, 100, 60, -21, 11, -7, 4, -2],
    [-2, 4, -7, 13, -26, 91, 71, -24, 13, -7, 4, -2],
    [-2, 4, -7, 13, -25, 81, 81, -25, 13, -7, 4, -2],
    [-2, 4, -7, 13, -24, 71, 91, -26, 13, -7, 4, -2],
    [-2, 4, -7, 11, -21, 60, 100, -25, 13, -7, 4, -2],
    [-2, 3, -6, 10, -18, 49, 108, -24, 12, -6, 4, -2],
    [-1, 3, -5, 8, -15, 38, 115, -21, 10, -6, 3, -1],
    [-1, 2, -4, 7, -12, 28, 120, -18, 8, -4, 3, -1],
    [-1, 2, -2, 4, -8, 18, 124, -13, 6, -3, 2, -1],
    [0, 1, -1, 2, -4, 8, 127, -7, 3, -2, 1, 0],
];

fn frame_planes(frame: &RefFrame) -> [TfPlane<'_, u16>; 3] {
    std::array::from_fn(|p| {
        let (data, stride, crop_width, crop_height) = match p {
            0 => (&frame.y, frame.stride, frame.width, frame.height),
            1 => (&frame.u, frame.stride_uv, frame.width_uv, frame.height_uv),
            _ => (&frame.v, frame.stride_uv, frame.width_uv, frame.height_uv),
        };
        TfPlane {
            data,
            stride,
            crop_width,
            crop_height,
        }
    })
}

fn pad_source(plane: &TfPlane<'_, u16>, stride: usize, height: usize) -> Vec<u16> {
    let mut padded = vec![0; stride * height];
    for (row, dst) in padded.chunks_exact_mut(stride).enumerate() {
        let off = row.min(plane.crop_height - 1) * plane.stride;
        let src = &plane.data[off..off + plane.crop_width];
        dst[..src.len()].copy_from_slice(src);
        dst[src.len()..].fill(src[src.len() - 1]);
    }
    padded
}

#[allow(clippy::too_many_arguments)]
fn predict_sharp_12(
    plane: &TfPlane<'_, u16>,
    (row, col): (usize, usize),
    (h, w): (usize, usize),
    (sy, sx): (u32, u32),
    mv: (i16, i16),
    bd: u8,
    dst: &mut [u16],
    stride: usize,
) {
    let py = (row as i32 * 16) + (i32::from(mv.0) << (1 - sy));
    let px = (col as i32 * 16) + (i32::from(mv.1) << (1 - sx));
    let sample = |r: i32, c: i32| {
        let y = r.clamp(0, plane.crop_height as i32 - 1) as usize;
        let x = c.clamp(0, plane.crop_width as i32 - 1) as usize;
        i32::from(plane.data[y * plane.stride + x])
    };
    let (r, c) = (py >> 4, px >> 4);
    if (px | py) & 15 == 0 {
        for y in 0..h {
            for x in 0..w {
                dst[y * stride + x] = sample(r + y as i32, c + x as i32) as u16;
            }
        }
        return;
    }
    let horiz = &SHARP_12[(px & 15) as usize];
    let vert = &SHARP_12[(py & 15) as usize];
    let (round0, round1) = aom_dsp::inter::single_ref_rounds(u32::from(bd));
    let bd = i32::from(bd);
    let vert_offset = bd + 14 - round0;
    let mut intermediate = [[0i16; 16]; 27];
    for (y, tmp) in intermediate.iter_mut().take(h + 11).enumerate() {
        for (x, out) in tmp.iter_mut().take(w).enumerate() {
            let mut sum = 1 << (bd + 6);
            for (k, &tap) in horiz.iter().enumerate() {
                sum += i32::from(tap) * sample(r + y as i32 - 5, c + x as i32 + k as i32 - 5);
            }
            *out = ((sum + (1 << (round0 - 1))) >> round0) as i16;
        }
    }
    let removal = (1 << (vert_offset - round1)) + (1 << (vert_offset - round1 - 1));
    for y in 0..h {
        for x in 0..w {
            let mut sum = 1 << vert_offset;
            for (k, &tap) in vert.iter().enumerate() {
                sum += i32::from(tap) * i32::from(intermediate[y + k][x]);
            }
            let value = ((sum + (1 << (round1 - 1))) >> round1) - removal;
            dst[y * stride + x] = value.clamp(0, (1 << bd) - 1) as u16;
        }
    }
}

fn block_motion(
    search: impl Fn((usize, usize), usize, (i32, i32)) -> SubpelResult,
    (row, col): (usize, usize),
) -> (SubpelResult, [(i16, i16); NUM_16X16], [i32; NUM_16X16]) {
    let whole = search((row, col), TF_BLOCK_DIM, (0, 0));
    let mse = |error: u32, size: usize| {
        ((error + (size * size / 2) as u32) / (size * size) as u32) as i32
    };
    let as_mv = |value: (i32, i32)| (value.0 as i16, value.1 as i16);
    let mut mids = [(0, 0); 4];
    let mut mid_mse = [0; 4];
    let mut subblocks = [(0, 0); NUM_16X16];
    let mut sub_mse = [0; NUM_16X16];
    for quad in 0..4 {
        let y = row + (quad / 2) * 32;
        let x = col + (quad % 2) * 32;
        let mid = search((y, x), 32, whole.best_mv);
        mids[quad] = as_mv(mid.best_mv);
        mid_mse[quad] = mse(mid.besterr, 32);
        for sub in 0..4 {
            let leaf = search((y + (sub / 2) * 16, x + (sub % 2) * 16), 16, mid.best_mv);
            subblocks[quad * 4 + sub] = as_mv(leaf.best_mv);
            sub_mse[quad * 4 + sub] = mse(leaf.besterr, 16);
        }
    }
    tf_determine_block_partition(
        as_mv(whole.best_mv),
        mse(whole.besterr, TF_BLOCK_DIM),
        &mids,
        &mid_mse,
        &mut subblocks,
        &mut sub_mse,
    );
    (whole, subblocks, sub_mse)
}

/// Filter a shown key frame using the following queued source. TPL uses the
/// result before the coding pass checks whether the input has luma noise.
pub(crate) fn filter_with_next_frame(
    source: &RefFrame,
    next: &RefFrame,
    cfg: &KeyFrameConfig,
    base_qindex: i32,
    stop: Option<&dyn enough::Stop>,
) -> Result<(RefFrame, bool), enough::StopReason> {
    const BLOCK: usize = TF_BLOCK_DIM;
    let src = frame_planes(source);
    let references = frame_planes(next);
    let num_planes = if cfg.monochrome { 1 } else { 3 };
    let (sx, sy) = (
        [0, cfg.ss_x as u32, cfg.ss_x as u32],
        [0, cfg.ss_y as u32, cfg.ss_y as u32],
    );
    let (w, h) = (
        source.width.next_multiple_of(BLOCK),
        source.height.next_multiple_of(BLOCK),
    );
    let strides = [w, w >> sx[1], w >> sx[2]];
    let input = std::array::from_fn::<_, 3, _>(|p| {
        if p < num_planes {
            pad_source(&src[p], strides[p], h >> sy[p])
        } else {
            Vec::new()
        }
    });
    let planes = std::array::from_fn::<_, 3, _>(|p| TfPlane {
        data: &input[p],
        stride: strides[p],
        crop_width: src[p].crop_width,
        crop_height: src[p].crop_height,
    });
    let planes = &planes[..num_planes];
    let noise: Vec<_> = estimate_noise_level(
        planes,
        u32::from(cfg.bit_depth),
        NOISE_ESTIMATION_EDGE_THRESHOLD,
    )
    .into_iter()
    .map(|estimate| estimate.unwrap_or(-1.0))
    .collect();
    let motion_cfg = FilterMotionConfig {
        bit_depth: cfg.bit_depth,
        q_factor: av1_convert_qindex_to_q(base_qindex, cfg.bit_depth) as i32,
        border: if cfg.sb_size_128 { 160 } else { 96 },
        sharpness: cfg.quality.sharpness,
    };
    let model = InterPartitionModel::new(next, cfg.cpu_used, true);
    let n = (0..num_planes)
        .map(|p| (BLOCK >> sx[p]) * (BLOCK >> sy[p]))
        .sum::<usize>();
    let (mut pred, mut accum, mut count) = (vec![0; n], vec![0; n], vec![0; n]);
    let [mut luma, mut u, mut v] = input.each_ref().map(|p| vec![0; p.len()]);
    let mut output = [
        TfPlaneMut {
            data: &mut luma,
            stride: strides[0],
        },
        TfPlaneMut {
            data: &mut u,
            stride: strides[1],
        },
        TfPlaneMut {
            data: &mut v,
            stride: strides[2],
        },
    ];
    let search = |pos, size, start| {
        model.temporal_filter_mv(planes[0].data, w, pos, size, start, motion_cfg)
    };
    for row in 0..h / BLOCK {
        let mut filter_strength = 5;
        for col in 0..w / BLOCK {
            if let Some(stop) = stop {
                stop.check()?;
            }
            let origin = (row * BLOCK, col * BLOCK);
            let (whole, subblocks, sub_mse) = block_motion(search, origin);
            if u64::from(whole.besterr) * 50 < u64::from(whole.sse) {
                filter_strength = filter_strength.min(1);
            }
            if cfg.quality.sharpness == 3 {
                const ZERO: [u16; BLOCK * BLOCK] = [0; BLOCK * BLOCK];
                let (variance, _) = aom_dsp::dist::highbd_variance(
                    &planes[0].data[origin.0 * w + origin.1..],
                    w,
                    &ZERO,
                    BLOCK,
                    BLOCK,
                    BLOCK,
                    cfg.bit_depth,
                );
                if i64::from(variance) <= 2 * i64::from(whole.distortion) {
                    filter_strength = filter_strength.min(3);
                }
            }
            let mut offset = 0;
            for p in 0..num_planes {
                let (bw, bh) = (16 >> sx[p], 16 >> sy[p]);
                let stride = BLOCK >> sx[p];
                let (row0, col0) = (origin.0 >> sy[p], origin.1 >> sx[p]);
                for (idx, &mv) in subblocks.iter().enumerate() {
                    let r = (idx / 8 * 2 + idx / 2 % 2) * bh;
                    let c = (idx / 4 % 2 * 2 + idx % 2) * bw;
                    predict_sharp_12(
                        &references[p],
                        (row0 + r, col0 + c),
                        (bh, bw),
                        (sy[p], sx[p]),
                        mv,
                        cfg.bit_depth,
                        &mut pred[offset + r * stride + c..],
                        stride,
                    );
                }
                offset += stride * (BLOCK >> sy[p]);
            }
            accum.fill(0);
            count.fill(0);
            tf_apply_temporal_filter_self(
                planes, BLOCK, BLOCK, row, col, &sx, &sy, &mut accum, &mut count,
            );
            let params = TfFilterParams {
                block_width: BLOCK,
                block_height: BLOCK,
                mb_row: row,
                mb_col: col,
                subsampling_x: sx,
                subsampling_y: sy,
                bd: u32::from(cfg.bit_depth),
                q_factor: motion_cfg.q_factor,
                filter_strength,
                wgt_calc_lvl: i32::from(cfg.cpu_used >= 3),
            };
            apply_temporal_filter(
                planes, &params, &noise, &subblocks, &sub_mse, &pred, &mut accum, &mut count,
            );
            tf_normalize_filtered_frame(
                &mut output[..num_planes],
                BLOCK,
                BLOCK,
                row,
                col,
                &sx,
                &sy,
                &accum,
                &count,
            );
        }
    }
    for (p, plane) in [&mut luma, &mut u, &mut v]
        .into_iter()
        .enumerate()
        .take(num_planes)
    {
        let width = src[p].crop_width;
        let height = src[p].crop_height;
        for row in 0..height {
            let start = row * strides[p];
            plane.copy_within(start..start + width, row * width);
        }
        plane.truncate(width * height);
    }
    let filtered = RefFrame::new(
        luma,
        u,
        v,
        source.width,
        source.width_uv,
        source.width,
        source.height,
        source.width_uv,
        source.height_uv,
        source.order_hint,
    );
    Ok((filtered, noise[0] > 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_frame_key_temporal_filter_matches_libaom_planes() {
        const SIZE: usize = 720;
        fn frame(order: i32, fractional: bool) -> RefFrame {
            let [y, u, v] = std::array::from_fn(|plane| {
                let size = if plane == 0 { SIZE } else { SIZE / 2 };
                let shift = if plane == 0 { 8 } else { 4 } * order as usize;
                (0..size)
                    .flat_map(|r| {
                        (0..size).map(move |c| {
                            if fractional {
                                let sample = |r: usize, c: usize| {
                                    let base = if plane == 0 {
                                        76 + (r / 15 + c / 18) % 90
                                    } else {
                                        110 + (r * 2 + c) % 40 + 3 * (plane - 1)
                                    };
                                    let seed = (c as u32 * 81817 + r as u32 * 35269)
                                        .wrapping_mul(0x9e37_79b9);
                                    ((base << 2) + ((seed ^ (seed >> 11)) % 4) as usize) as u16
                                };
                                let a = sample(r, c);
                                if order == 0 {
                                    return a;
                                }
                                let b = sample(r, c.saturating_sub(1));
                                let c0 = sample(r.saturating_sub(1), c);
                                let d = sample(r.saturating_sub(1), c.saturating_sub(1));
                                return (a + b + c0 + d + 2) >> 2;
                            }
                            let c = c.saturating_sub(shift);
                            let value = if plane == 0 {
                                40 + (r * 3 + c * 5) % 160
                            } else {
                                110 + (r * 2 + c) % 40 + 3 * (plane - 1)
                            };
                            (value << 2) as u16
                        })
                    })
                    .collect::<Vec<_>>()
            });
            RefFrame::new(
                y,
                u,
                v,
                SIZE,
                SIZE / 2,
                SIZE,
                SIZE,
                SIZE / 2,
                SIZE / 2,
                order,
            )
        }

        // Full visible planes from libaom 3.15.3's temporal filter, lag 2.
        let cases = [
            (
                3,
                false,
                [
                    0x4a73_a5dd_da85_cf34,
                    0x5e88_5d04_5e36_3601,
                    0x7ec3_36b5_d96e_bb11,
                ],
            ),
            (
                2,
                true,
                [
                    0xf814_9c80_9865_8e15,
                    0x62da_c4ff_39ff_d350,
                    0x0ee8_e49b_f86f_3540,
                ],
            ),
        ];
        for (speed, fractional, expected) in cases {
            let mut cfg = KeyFrameConfig::allintra_speed0(SIZE, SIZE, 10, false, 1, 1, 42);
            cfg.cpu_used = speed;
            cfg.sb_size_128 = true;
            let (filtered, use_for_keyframe) = filter_with_next_frame(
                &frame(0, fractional),
                &frame(1, fractional),
                &cfg,
                168,
                None,
            )
            .unwrap();
            assert_eq!(use_for_keyframe, fractional);
            for (plane, (pixels, expected)) in [&filtered.y, &filtered.u, &filtered.v]
                .into_iter()
                .zip(expected)
                .enumerate()
            {
                let hash = pixels
                    .iter()
                    .fold(14_695_981_039_346_656_037u64, |hash, &v| {
                        (hash ^ u64::from(v)).wrapping_mul(1_099_511_628_211)
                    });
                assert_eq!(hash, expected, "speed {speed}, plane {plane}");
            }
        }
    }
}
