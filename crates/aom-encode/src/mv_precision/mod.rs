//! GOOD's frame-to-frame motion precision model from libaom's mv_prec.c.

mod weights;

use aom_dsp::entropy::{
    cdf::update_cdf,
    partition::{get_mv_class, get_mv_joint},
};
use aom_dsp::txb::cost_symbol;

use crate::encode_sb::{LeafWinner, SbEncodeEnv, SbTree};
use crate::inter_costs::MotionVectorCdfs;
use crate::rd::FrameUpdateType;
use crate::rdopt_mv::{PredMode, get_single_mode};
use crate::tx_search::{BLK_H_B, BLK_W_B};

#[derive(Clone, Copy, Default)]
pub(crate) struct MotionStats {
    order: i32,
    qindex: i32,
    inter_count: i32,
    intra_count: i32,
    default_mvs: i32,
    joints: [i32; 4],
    low_bits: [i32; 2],
    total_rate: i32,
    quarter_rate: i32,
    texture: [i32; 3],
}

pub(crate) fn uses_previous_motion(speed: i32, update_type: FrameUpdateType) -> bool {
    (0..3).contains(&speed)
        && !matches!(
            update_type,
            FrameUpdateType::Overlay | FrameUpdateType::IntnlOverlay
        )
}

impl MotionStats {
    pub(crate) fn collect(
        env: &SbEncodeEnv<'_>,
        trees: &[SbTree],
        mut cdfs: MotionVectorCdfs,
        (order, qindex): (i32, i32),
        high_precision: bool,
    ) -> Self {
        let mut stats = Self {
            order,
            qindex,
            ..Self::default()
        };
        let sb_size = BLK_W_B[env.sb_size];
        let columns = (env.mi_cols as usize * 4).div_ceil(sb_size);
        for (index, tree) in trees.iter().enumerate() {
            let row = index / columns * sb_size;
            let col = index % columns * sb_size;
            visit(tree, row, col, sb_size, &mut |leaf, row, col| {
                if row >= env.mi_rows as usize * 4 || col >= env.mi_cols as usize * 4 {
                    return;
                }
                if !leaf.is_inter {
                    stats.intra_count += 1;
                    return;
                }
                stats.inter_count += 1;
                let refs = 1 + usize::from(leaf.ref_frame1 > 0);
                let mode = PredMode::from_i32(leaf.inter_mode);
                for side in 0..refs {
                    let new_mv = leaf.skip_mode_second_mv.is_none()
                        && mode.and_then(|mode| get_single_mode(mode, side))
                            == Some(PredMode::NewMv);
                    if new_mv {
                        let delta = if side == 0 {
                            leaf.motion.expect("NEWMV syntax").delta
                        } else {
                            leaf.motion_mode
                                .compound
                                .expect("compound NEWMV syntax")
                                .second_delta
                        };
                        stats.add_delta(&mut cdfs, delta, high_precision);
                    } else {
                        stats.default_mvs += 1;
                    }
                }

                let (w, h) = (BLK_W_B[leaf.bsize], BLK_H_B[leaf.bsize]);
                let stride = env.stride;
                let src = &env.src_y[row * stride + col..];
                let shift = env.bd - 8;
                for row in 0..h - 1 {
                    let row = row * stride;
                    for col in 0..w - 1 {
                        let p = row + col;
                        let horizontal = i32::from(src[p].abs_diff(src[p + 1]) >> shift);
                        let vertical = i32::from(src[p].abs_diff(src[p + stride]) >> shift);
                        stats.texture[0] = stats.texture[0].wrapping_add(horizontal);
                        stats.texture[1] = stats.texture[1].wrapping_add(vertical);
                        stats.texture[2] = stats.texture[2].wrapping_add(horizontal * vertical);
                    }
                }
            });
        }
        stats
    }

    fn add_delta(&mut self, cdfs: &mut MotionVectorCdfs, (row, col): (i32, i32), hp: bool) {
        let joint = get_mv_joint(row, col) as usize;
        let quarter = if hp {
            (row / 2 * 2, col / 2 * 2)
        } else {
            (row, col)
        };
        let quarter_joint = get_mv_joint(quarter.0, quarter.1) as usize;
        self.quarter_rate += symbol_cost(&cdfs.joints, quarter_joint);
        self.total_rate += cost_and_update(&mut cdfs.joints, joint);
        self.joints[joint] += 1;
        for ((delta, quarter), cdf) in [(row, quarter.0), (col, quarter.1)]
            .into_iter()
            .zip(&mut cdfs.components)
        {
            if delta == 0 {
                continue;
            }
            let (class, offset) = get_mv_class(delta.abs() - 1);
            let integer = (offset >> 3) as usize;
            let fraction = ((offset >> 1) & 3) as usize;
            let high_bit = (offset & 1) as usize;
            let mut rate = cost_and_update(&mut cdf[..3], usize::from(delta < 0));
            rate += cost_and_update(&mut cdf[3..15], class as usize);
            let (fraction_start, high_start) = if class == 0 {
                rate += cost_and_update(&mut cdf[15..18], integer);
                (48 + integer * 5, 63)
            } else {
                for i in 0..class as usize {
                    let start = 18 + i * 3;
                    rate += cost_and_update(&mut cdf[start..start + 3], (integer >> i) & 1);
                }
                (58, 66)
            };
            // Libaom tracks the fractional CDF even on integer-MV frames.
            rate += cost_and_update(&mut cdf[fraction_start..fraction_start + 5], fraction);
            if quarter != 0 {
                self.quarter_rate += rate;
            }
            if hp {
                rate += cost_and_update(&mut cdf[high_start..high_start + 3], high_bit);
            }
            self.total_rate += rate;
            self.low_bits[high_bit] += 1;
        }
    }

    pub(crate) fn use_high_precision(
        &self,
        order: i32,
        qindex: i32,
        (w, h): (usize, usize),
    ) -> bool {
        let area = (w * h) as f32;
        let density = |value: i32| value as f32 / area;
        let mut features = [
            qindex as f32,
            self.qindex as f32,
            (order - self.order) as f32,
            density(self.inter_count),
            density(self.intra_count),
            density(self.default_mvs),
            density(self.joints[0]),
            density(self.joints[1]),
            density(self.joints[2]),
            density(self.joints[3]),
            density(self.low_bits[0]),
            density(self.low_bits[1]),
            // The model's actual and eighth-pel rates use the same observed
            // deltas and symbols.
            density(self.total_rate),
            density(self.total_rate),
            density(self.quarter_rate),
            density(self.texture[0]),
            density(self.texture[1]),
            density(self.texture[2]),
        ];
        for (index, feature) in features.iter_mut().enumerate() {
            *feature = (*feature - weights::MEAN[index]) / weights::STDDEV[index];
        }
        let mut score = [0.0];
        crate::cnn_partition::nn::nn_predict_dispatched(
            &features,
            &[32],
            &[&weights::LAYER0, &weights::LAYER1],
            &[&weights::BIAS0, &weights::BIAS1],
            1,
            true,
            &mut score,
        );
        score[0] >= 0.0
    }
}

fn symbol_cost(cdf: &[u16], symbol: usize) -> i32 {
    let previous = if symbol == 0 {
        32768
    } else {
        i32::from(cdf[symbol - 1])
    };
    cost_symbol((previous - i32::from(cdf[symbol])).max(4))
}

fn cost_and_update(cdf: &mut [u16], symbol: usize) -> i32 {
    let rate = symbol_cost(cdf, symbol);
    update_cdf(cdf, symbol as i32, cdf.len() - 1);
    rate
}

fn visit<F: FnMut(&LeafWinner, usize, usize)>(
    tree: &SbTree,
    row: usize,
    col: usize,
    size: usize,
    leaf: &mut F,
) {
    let half = size / 2;
    let quarter = size / 4;
    let emit = |leaf: &mut F, blocks: &[LeafWinner], positions: &[(usize, usize)]| {
        for (winner, &(dr, dc)) in blocks.iter().zip(positions) {
            leaf(winner, row + dr, col + dc);
        }
    };
    match tree {
        SbTree::Absent => {}
        SbTree::Leaf(winner) => leaf(winner, row, col),
        SbTree::Split(children) => {
            for (i, child) in children.iter().enumerate() {
                visit(child, row + i / 2 * half, col + i % 2 * half, half, leaf);
            }
        }
        SbTree::Horz(blocks) => emit(leaf, blocks.as_slice(), &[(0, 0), (half, 0)]),
        SbTree::Vert(blocks) => emit(leaf, blocks.as_slice(), &[(0, 0), (0, half)]),
        SbTree::HorzA(blocks) => emit(leaf, blocks.as_slice(), &[(0, 0), (0, half), (half, 0)]),
        SbTree::HorzB(blocks) => emit(leaf, blocks.as_slice(), &[(0, 0), (half, 0), (half, half)]),
        SbTree::VertA(blocks) => emit(leaf, blocks.as_slice(), &[(0, 0), (half, 0), (0, half)]),
        SbTree::VertB(blocks) => emit(leaf, blocks.as_slice(), &[(0, 0), (0, half), (half, half)]),
        SbTree::Horz4(blocks) | SbTree::Vert4(blocks) => {
            for (i, block) in blocks.iter().enumerate() {
                if let Some(winner) = block {
                    let distance = i * quarter;
                    if matches!(tree, SbTree::Horz4(_)) {
                        leaf(winner, row + distance, col);
                    } else {
                        leaf(winner, row, col + distance);
                    }
                }
            }
        }
    }
}
