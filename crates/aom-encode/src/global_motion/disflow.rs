//! Dense inverse-search flow and FAST-9 feature selection for global motion.
//! Uses the pyramid and interpolation rules from libaom's disflow.c.

const PATCH: usize = 8;
const INTERP_BITS: i32 = 14;

struct Image {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl Image {
    #[inline]
    fn get(&self, x: i32, y: i32) -> i32 {
        let x = x.clamp(0, self.width as i32 - 1) as usize;
        let y = y.clamp(0, self.height as i32 - 1) as usize;
        i32::from(self.pixels[y * self.width + x])
    }
}

fn cubic_kernel(x: f64) -> [f64; 4] {
    let x2 = x * x;
    let x3 = x2 * x;
    [
        -0.5 * x + x2 - 0.5 * x3,
        1.0 - 2.5 * x2 + 1.5 * x3,
        0.5 * x + 2.0 * x2 - 1.5 * x3,
        -0.5 * x2 + 0.5 * x3,
    ]
}

fn fixed_kernel(x: f64) -> [i32; 4] {
    cubic_kernel(x).map(|value| (value * f64::from(1 << INTERP_BITS)).round_ties_even() as i32)
}

#[inline]
fn round_shift(value: i32, bits: i32) -> i32 {
    (value + (1 << (bits - 1))) >> bits
}

/// Refine one flow vector on the 8×8 patch at (x, y).
fn refine_point(src: &Image, reference: &Image, x: i32, y: i32, flow: &mut [f64; 2]) {
    let mut gradients = [[[0i32; 2]; PATCH]; PATCH];
    let mut src_patch = [[0i32; PATCH]; PATCH];
    let (mut xx, mut xy, mut yy) = (1i32, 0i32, 1i32);
    for j in 0..PATCH {
        let sy = y + j as i32;
        for i in 0..PATCH {
            let sx = x + i as i32;
            let mut dx = 0;
            let mut dy = 0;
            for (offset, weight) in [(-1, 1), (0, 2), (1, 1)] {
                dx += weight * (src.get(sx - 1, sy + offset) - src.get(sx + 1, sy + offset));
                dy += weight * (src.get(sx + offset, sy - 1) - src.get(sx + offset, sy + 1));
            }
            gradients[j][i] = [dx, dy];
            src_patch[j][i] = src.get(sx, sy) << 3;
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
    }
    let (xx, xy, yy) = (f64::from(xx), f64::from(xy), f64::from(yy));
    let inverse_det = 1.0 / (xx * yy - xy * xy);
    let inv = [yy * inverse_det, -xy * inverse_det, xx * inverse_det];
    for _ in 0..4 {
        let u = flow[0].floor();
        let v = flow[1].floor();
        let start_x = (x + u as i32).clamp(-9, reference.width as i32);
        let start_y = (y + v as i32).clamp(-9, reference.height as i32);
        let hk = fixed_kernel(flow[0] - u);
        let vk = fixed_kernel(flow[1] - v);
        let mut horizontal = [[0; PATCH]; PATCH + 3];
        for (j, row) in horizontal.iter_mut().enumerate() {
            let y = start_y + j as i32 - 1;
            for (i, sample) in row.iter_mut().enumerate() {
                let x = start_x + i as i32 - 1;
                let value = hk
                    .iter()
                    .enumerate()
                    .map(|(k, &coef)| coef * reference.get(x + k as i32, y))
                    .sum();
                *sample = round_shift(value, INTERP_BITS - 6);
            }
        }
        let (mut bx, mut by) = (0i32, 0i32);
        for j in 0..PATCH {
            for i in 0..PATCH {
                let value = vk
                    .iter()
                    .enumerate()
                    .map(|(k, &coef)| coef * horizontal[j + k][i])
                    .sum();
                let dt = round_shift(value, INTERP_BITS + 3) - src_patch[j][i];
                bx += gradients[j][i][0] * dt;
                by += gradients[j][i][1] * dt;
            }
        }
        let (bx, by) = (f64::from(bx), f64::from(by));
        let u = inv[0] * bx + inv[1] * by;
        let v = inv[1] * bx + inv[2] * by;
        flow[0] += u.clamp(-2.0, 2.0);
        flow[1] += v.clamp(-2.0, 2.0);
        if u.abs() + v.abs() < 0.125 {
            break;
        }
    }
}

const FLOW_SHIFT: usize = 3;
const FLOW_CELL: usize = 1 << FLOW_SHIFT;
const FLOW_CENTER: usize = FLOW_CELL / 2 - 1;
const CIRCLE: [(i32, i32); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// FAST-9 corners after strict 3×3 non-maximum suppression.
fn corners(
    image: &Image,
    stop: Option<&dyn how_far::Pulse>,
) -> Result<Vec<((i32, i32), u8)>, enough::StopReason> {
    let (w, h) = (image.width, image.height);
    if w <= 6 || h <= 6 {
        return Ok(Vec::new());
    }
    let mut scores = vec![0u8; w * h];
    for y in 3..h - 3 {
        if let Some(stop) = stop {
            stop.check()?;
        }
        for x in 3..w - 3 {
            const BARRIER: i32 = 18;
            let center = i32::from(image.pixels[y * w + x]);
            let circle = |i: usize| {
                let (dx, dy) = CIRCLE[i];
                i32::from(image.pixels[(y as i32 + dy) as usize * w + (x as i32 + dx) as usize])
                    - center
            };
            let cardinals = [circle(0), circle(4), circle(8), circle(12)];
            if cardinals.iter().filter(|&&v| v > BARRIER).count() < 2
                && cardinals.iter().filter(|&&v| v < -BARRIER).count() < 2
            {
                continue;
            }
            let mut values = [0; 24];
            for (i, value) in values.iter_mut().enumerate() {
                *value = circle(i & 15);
            }
            let mut score = BARRIER;
            for arc in values.windows(9) {
                if arc[0] <= score && arc[0] >= -score {
                    continue;
                }
                let mut darkest = arc[0];
                let mut brightest = arc[0];
                for &value in &arc[1..] {
                    darkest = darkest.min(value);
                    brightest = brightest.max(value);
                }
                score = score.max(darkest).max(-brightest);
            }
            if score > BARRIER {
                scores[y * w + x] = (score - 1) as u8;
            }
        }
    }
    let mut corners = Vec::new();
    for y in 3..h - 3 {
        if let Some(stop) = stop {
            stop.check()?;
        }
        for x in 3..w - 3 {
            let pos = y * w + x;
            let score = scores[pos];
            if score > 0
                && [
                    pos - w - 1,
                    pos - w,
                    pos - w + 1,
                    pos - 1,
                    pos + 1,
                    pos + w - 1,
                    pos + w,
                    pos + w + 1,
                ]
                .into_iter()
                .all(|i| scores[i] < score)
            {
                corners.push(((x as i32, y as i32), score));
            }
        }
    }
    Ok(corners)
}

struct FlowField {
    width: usize,
    height: usize,
    pixels: Vec<[f64; 2]>,
}

impl FlowField {
    fn empty(w: usize, h: usize) -> Self {
        Self {
            width: w,
            height: h,
            pixels: vec![[0.0; 2]; w * h],
        }
    }

    fn get(&self, x: i32, y: i32) -> [f64; 2] {
        let x = x.clamp(0, self.width as i32 - 1) as usize;
        let y = y.clamp(0, self.height as i32 - 1) as usize;
        self.pixels[y * self.width + x]
    }

    fn upscale(&self, w: usize, h: usize) -> Self {
        const KERNELS: [[f64; 4]; 2] = [
            [-3.0 / 128.0, 29.0 / 128.0, 111.0 / 128.0, -9.0 / 128.0],
            [-9.0 / 128.0, 111.0 / 128.0, 29.0 / 128.0, -3.0 / 128.0],
        ];
        let mut h_pass = Self::empty(self.width * 2, self.height);
        for y in 0..self.height {
            for x in 0..h_pass.width {
                let kernel = &KERNELS[x & 1];
                let x0 = x.div_ceil(2) as i32 - 2;
                let mut pixel = [0.0; 2];
                for (k, &coef) in kernel.iter().enumerate() {
                    let [u, v] = self.get(x0 + k as i32, y as i32);
                    pixel[0] += u * coef;
                    pixel[1] += v * coef;
                }
                h_pass.pixels[y * h_pass.width + x] = pixel.map(|v| 2.0 * v);
            }
        }
        let mut output = Self::empty(w, h);
        for y in 0..h {
            let py = y.min(2 * self.height - 1);
            let kernel = &KERNELS[py & 1];
            let y0 = py.div_ceil(2) as i32 - 2;
            for x in 0..w {
                let mut pixel = [0.0; 2];
                for (k, &coef) in kernel.iter().enumerate() {
                    let [u, v] = h_pass.get(x as i32, y0 + k as i32);
                    pixel[0] += u * coef;
                    pixel[1] += v * coef;
                }
                output.pixels[y * w + x] = pixel;
            }
        }
        output
    }

    fn sample(&self, x: i32, y: i32) -> Option<[f64; 2]> {
        let (x, y) = (x - FLOW_CENTER as i32, y - FLOW_CENTER as i32);
        let (fx, fy) = (x >> FLOW_SHIFT, y >> FLOW_SHIFT);
        if fx < 1 || fy < 1 || fx + 2 >= self.width as i32 || fy + 2 >= self.height as i32 {
            return None;
        }
        let hk = cubic_kernel(f64::from(x & 7) / 8.0);
        let vk = cubic_kernel(f64::from(y & 7) / 8.0);
        let mut result = [0.0; 2];
        for (j, &v_coef) in vk.iter().enumerate() {
            let mut row = [0.0; 2];
            for (i, &h_coef) in hk.iter().enumerate() {
                let [u, v] = self.get(fx + i as i32 - 1, fy + j as i32 - 1);
                row[0] += u * h_coef;
                row[1] += v * h_coef;
            }
            result[0] += row[0] * v_coef;
            result[1] += row[1] * v_coef;
        }
        Some(result)
    }
}

fn flow_field(
    source: &[Image],
    reference: &[Image],
    stop: Option<&dyn how_far::Pulse>,
) -> Result<FlowField, enough::StopReason> {
    let top = source.last().unwrap();
    let mut field = FlowField::empty(top.width >> FLOW_SHIFT, top.height >> FLOW_SHIFT);
    for level in (1..source.len()).rev() {
        let src = &source[level];
        for j in 0..field.height {
            if let Some(stop) = stop {
                stop.check()?;
            }
            for i in 0..field.width {
                // The center of each 8-pixel cell is the center of its 8×8 patch.
                let x = (i * FLOW_CELL) as i32;
                let y = (j * FLOW_CELL) as i32;
                refine_point(
                    src,
                    &reference[level],
                    x,
                    y,
                    &mut field.pixels[j * field.width + i],
                );
            }
        }
        let finer = &source[level - 1];
        field = field.upscale(finer.width >> FLOW_SHIFT, finer.height >> FLOW_SHIFT);
    }
    Ok(field)
}

pub(super) struct FlowPyramid(Vec<Image>);

impl FlowPyramid {
    pub(super) fn new(
        plane: &[u16],
        stride: usize,
        (width, height): (usize, usize),
        bit_depth: u8,
        stop: Option<&dyn how_far::Pulse>,
    ) -> Result<Self, enough::StopReason> {
        let levels = width.min(height).ilog2().saturating_sub(3).clamp(1, 12);
        let mut pyramid = Vec::with_capacity(levels as usize);
        let mut pixels = Vec::with_capacity(width * height);
        for row in 0..height {
            if let Some(stop) = stop {
                stop.check()?;
            }
            pixels.extend(
                plane[row * stride..row * stride + width]
                    .iter()
                    .map(|&v| (v >> (bit_depth - 8)) as u8),
            );
        }
        pyramid.push(Image {
            width,
            height,
            pixels,
        });
        for _ in 1..levels {
            if let Some(stop) = stop {
                stop.check()?;
            }
            let finer = pyramid.last().unwrap();
            let (width, height) = (finer.width / 2, finer.height / 2);
            let mut pixels = vec![0; width * height];
            // Crop an odd terminal row/column before the exact factor-of-two resize.
            crate::resize::resize_plane(
                &finer.pixels,
                (2 * height) as i32,
                (2 * width) as i32,
                finer.width as i32,
                &mut pixels,
                height as i32,
                width as i32,
                width as i32,
            );
            pyramid.push(Image {
                width,
                height,
                pixels,
            });
        }
        Ok(Self(pyramid))
    }

    pub(super) fn features(
        &self,
        stop: Option<&dyn how_far::Pulse>,
    ) -> Result<Vec<(i32, i32)>, enough::StopReason> {
        const MAX_CORNERS: usize = 4096;
        let corners = corners(&self.0[0], stop)?;
        if corners.len() <= MAX_CORNERS {
            return Ok(corners.into_iter().map(|(point, _)| point).collect());
        }
        let mut histogram = [0usize; 256];
        for &(_, score) in &corners {
            histogram[usize::from(score)] += 1;
        }
        let mut remaining = MAX_CORNERS;
        let threshold = histogram
            .iter()
            .enumerate()
            .rev()
            .find_map(|(score, &count)| {
                if count > remaining {
                    Some(score as u8)
                } else {
                    remaining -= count;
                    None
                }
            })
            .unwrap();
        Ok(corners
            .into_iter()
            .filter_map(|(point, score)| (score > threshold).then_some(point))
            .collect())
    }

    pub(super) fn estimate(
        &self,
        reference: &Self,
        features: &[(i32, i32)],
        stop: Option<&dyn how_far::Pulse>,
    ) -> Result<Option<super::ransac::MotionModel>, enough::StopReason> {
        let field = flow_field(&self.0, &reference.0, stop)?;
        let mut points = Vec::with_capacity(features.len());
        for (index, &(x, y)) in features.iter().enumerate() {
            if index % 64 == 0 {
                if let Some(stop) = stop {
                    stop.check()?;
                }
            }
            if let Some(mut flow) = field.sample(x, y) {
                refine_point(
                    &self.0[0],
                    &reference.0[0],
                    x - FLOW_CENTER as i32,
                    y - FLOW_CENTER as i32,
                    &mut flow,
                );
                let (x, y) = (f64::from(x), f64::from(y));
                points.push(super::ransac::Point {
                    x,
                    y,
                    rx: x + flow[0],
                    ry: y + flow[1],
                });
            }
        }
        Ok(super::ransac::estimate(&points))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The source, inlier count, and model are pinned against the C DISFLOW
    /// estimator, covering odd pyramid dimensions as well as FAST-9 and fit.
    #[test]
    fn disflow_rotzoom_matches_libaom() {
        fn content(x: i32, y: i32) -> u16 {
            let z = (x as u32).wrapping_mul(379_153) ^ (y as u32).wrapping_mul(154_871);
            ((z ^ (z >> 13)).wrapping_mul(2_246_822_519) >> 24) as u16
        }
        let (w, h) = (73, 67);
        let source: Vec<_> = (0..h)
            .flat_map(|y| (0..w).map(move |x| content(x, y) << 2))
            .collect();
        let reference: Vec<_> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| content(x + 2 + (y - h / 2) / 9, y - 1 - (x - w / 2) / 9) << 2)
            })
            .collect();
        let dims = (w as usize, h as usize);
        let source = FlowPyramid::new(&source, dims.0, dims, 10, None).unwrap();
        let reference = FlowPyramid::new(&reference, dims.0, dims, 10, None).unwrap();
        let points = source.features(None).unwrap();
        let model = source.estimate(&reference, &points, None).unwrap().unwrap();
        assert_eq!(model.inliers.len(), 207);
        assert_eq!(
            model.params.map(f64::to_bits),
            [
                0x3fea_4b7a_8032_aadd,
                0xbffd_794f_f04d_6bb4,
                0x3fef_c659_d90e_7e36,
                0xbfb4_c282_0288_cdef,
                0x3fb4_c282_0288_cdef,
                0x3fef_c659_d90e_7e36,
            ],
        );
    }
}
