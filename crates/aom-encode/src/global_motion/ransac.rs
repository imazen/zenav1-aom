//! The rotzoom branch of libaom's deterministic RANSAC fit.

use crate::noise_model::linsolve;

#[derive(Clone, Copy)]
pub(super) struct Point {
    pub x: f64,
    pub y: f64,
    pub rx: f64,
    pub ry: f64,
}

pub(super) struct MotionModel {
    pub params: [f64; 6],
    pub inliers: Vec<(i32, i32)>,
}

fn solve_rotzoom(points: &[Point], indices: &[usize]) -> Option<[f64; 6]> {
    let mut normal = [0.0; 16];
    let mut rhs = [0.0; 4];
    let mut params = [0.0; 6];
    for &index in indices {
        let point = points[index];
        for (row, target) in [
            ([1.0, 0.0, point.x, point.y], point.rx),
            ([0.0, 1.0, point.y, -point.x], point.ry),
        ] {
            for (i, a) in row.into_iter().enumerate() {
                for (j, b) in row.into_iter().enumerate() {
                    normal[i * 4 + j] += a * b;
                }
                rhs[i] += a * target;
            }
        }
    }
    if !linsolve(4, &mut normal, 4, &mut rhs, &mut params[..4]) {
        return None;
    }
    params[4] = -params[3];
    params[5] = params[2];
    Some(params)
}

fn score(points: &[Point], params: &[f64; 6], inliers: &mut Vec<usize>) -> f64 {
    inliers.clear();
    let mut sse = 0.0;
    for (index, p) in points.iter().enumerate() {
        let dx = (params[2] * p.x + params[3] * p.y + params[0]) - p.rx;
        let dy = (params[4] * p.x + params[5] * p.y + params[1]) - p.ry;
        let error = dx * dx + dy * dy;
        if error < 1.25 * 1.25 {
            inliers.push(index);
            sse += error;
        }
    }
    sse
}

/// LibAOM uses one rotzoom model per reference, seeded by the correspondence count.
pub(super) fn estimate(points: &[Point]) -> Option<MotionModel> {
    if points.len() < 10 {
        return None;
    }
    let mut seed = points.len() as u32;
    let mut pick = || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        ((u64::from(seed) * points.len() as u64) >> 32) as usize
    };
    let min_inliers = (points.len() / 10).max(2);
    let mut best = Vec::with_capacity(points.len());
    let mut current = Vec::with_capacity(points.len());
    let mut best_error = 0.0;
    for _ in 0..20 {
        let first = pick();
        let second = loop {
            let point = pick();
            if point != first {
                break point;
            }
        };
        if let Some(params) = solve_rotzoom(points, &[first, second]) {
            let error = score(points, &params, &mut current);
            if current.len() >= min_inliers
                && (current.len() > best.len() || current.len() == best.len() && error < best_error)
            {
                std::mem::swap(&mut best, &mut current);
                best_error = error;
            }
        }
    }
    if best.is_empty() {
        return None;
    }
    let mut params = [0.0; 6];
    for _ in 0..5 {
        params = solve_rotzoom(points, &best)?;
        score(points, &params, &mut current);
        if current.len() <= best.len() {
            break;
        }
        std::mem::swap(&mut best, &mut current);
    }
    Some(MotionModel {
        params,
        inliers: best
            .into_iter()
            .map(|index| {
                let p = points[index];
                (p.x.round_ties_even() as i32, p.y.round_ties_even() as i32)
            })
            .collect(),
    })
}
