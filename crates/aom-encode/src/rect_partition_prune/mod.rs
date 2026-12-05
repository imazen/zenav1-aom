//! GOOD's post-SPLIT directional rectangle pruning model.

mod weights;

use crate::cnn_partition::nn::{nn_predict_dispatched, softmax};
use crate::encode_sb::SbEncodeEnv;
use crate::partition::split_subsize;
use crate::partition_pick::perpixel_variance_y;
use crate::tx_search::MI_SIZE_WIDE_B;
use weights::*;

struct Model {
    weights: [&'static [f32]; 2],
    biases: [&'static [f32]; 2],
    threshold: f32,
}

const MODELS: [Model; 5] = [
    Model {
        weights: [&WEIGHTS_8_LAYER0, &WEIGHTS_8_LAYER1],
        biases: [&BIAS_8_LAYER0, &BIAS_8_LAYER1],
        threshold: 0.01,
    },
    Model {
        weights: [&WEIGHTS_16_LAYER0, &WEIGHTS_16_LAYER1],
        biases: [&BIAS_16_LAYER0, &BIAS_16_LAYER1],
        threshold: 0.01,
    },
    Model {
        weights: [&WEIGHTS_32_LAYER0, &WEIGHTS_32_LAYER1],
        biases: [&BIAS_32_LAYER0, &BIAS_32_LAYER1],
        threshold: 0.004,
    },
    Model {
        weights: [&WEIGHTS_64_LAYER0, &WEIGHTS_64_LAYER1],
        biases: [&BIAS_64_LAYER0, &BIAS_64_LAYER1],
        threshold: 0.002,
    },
    Model {
        weights: [&WEIGHTS_128_LAYER0, &WEIGHTS_128_LAYER1],
        biases: [&BIAS_128_LAYER0, &BIAS_128_LAYER1],
        threshold: 0.002,
    },
];

/// `av1_ml_prune_rect_partition`. Returns the HORZ and VERT prune flags.
pub(crate) fn predict(
    env: &SbEncodeEnv<'_>,
    (mi_row, mi_col, bsize): (i32, i32, usize),
    best_rd: i64,
    none_rd: i64,
    split_rd: [i64; 4],
) -> [bool; 2] {
    const RD_LIMIT: i64 = 1_000_000_000;
    if best_rd >= RD_LIMIT {
        return [false; 2];
    }
    let index = match bsize {
        3 => 0,
        6 => 1,
        9 => 2,
        12 => 3,
        15 => 4,
        _ => return [false; 2],
    };
    let model = &MODELS[index];
    let mut features = [1.0; 9];
    let best_rd = best_rd.max(1) as f32;
    for (feature, rd) in features
        .iter_mut()
        .zip([none_rd].into_iter().chain(split_rd))
    {
        if (1..RD_LIMIT).contains(&rd) {
            *feature = rd as f32 / best_rd;
        }
    }

    let off = env.y_off(mi_row, mi_col);
    let whole = perpixel_variance_y(env.src_y, off, env.stride, bsize, env.bd).max(1) as f32;
    let subsize = split_subsize(bsize);
    let half = 4 * MI_SIZE_WIDE_B[subsize];
    for (index, feature) in features[5..].iter_mut().enumerate() {
        let off = off + half * (index % 2 + index / 2 * env.stride);
        *feature = perpixel_variance_y(env.src_y, off, env.stride, subsize, env.bd) as f32 / whole;
    }

    let mut scores = [0.0; 3];
    nn_predict_dispatched(
        &features,
        &[32],
        &model.weights,
        &model.biases,
        3,
        true,
        &mut scores,
    );
    let probabilities = softmax(scores);
    [
        probabilities[1] <= model.threshold,
        probabilities[2] <= model.threshold,
    ]
}
