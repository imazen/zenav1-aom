//! GOOD's post-NONE partition breakout model.

mod weights;

use weights::*;

struct Model {
    weights: [&'static [f32]; 2],
    biases: [&'static [f32]; 2],
}

const SD_MODELS: [Model; 5] = [
    Model {
        weights: [&SD_WEIGHTS_128_LAYER0, &SD_WEIGHTS_128_LAYER1],
        biases: [&SD_BIAS_128_LAYER0, &SD_BIAS_128_LAYER1],
    },
    Model {
        weights: [&SD_WEIGHTS_64_LAYER0, &SD_WEIGHTS_64_LAYER1],
        biases: [&SD_BIAS_64_LAYER0, &SD_BIAS_64_LAYER1],
    },
    Model {
        weights: [&SD_WEIGHTS_32_LAYER0, &SD_WEIGHTS_32_LAYER1],
        biases: [&SD_BIAS_32_LAYER0, &SD_BIAS_32_LAYER1],
    },
    Model {
        weights: [&SD_WEIGHTS_16_LAYER0, &SD_WEIGHTS_16_LAYER1],
        biases: [&SD_BIAS_16_LAYER0, &SD_BIAS_16_LAYER1],
    },
    Model {
        weights: [&SD_WEIGHTS_8_LAYER0, &SD_WEIGHTS_8_LAYER1],
        biases: [&SD_BIAS_8_LAYER0, &SD_BIAS_8_LAYER1],
    },
];

const HD_MODELS: [Model; 5] = [
    Model {
        weights: [&HD_WEIGHTS_128_LAYER0, &HD_WEIGHTS_128_LAYER1],
        biases: [&HD_BIAS_128_LAYER0, &HD_BIAS_128_LAYER1],
    },
    Model {
        weights: [&HD_WEIGHTS_64_LAYER0, &HD_WEIGHTS_64_LAYER1],
        biases: [&HD_BIAS_64_LAYER0, &HD_BIAS_64_LAYER1],
    },
    Model {
        weights: [&HD_WEIGHTS_32_LAYER0, &HD_WEIGHTS_32_LAYER1],
        biases: [&HD_BIAS_32_LAYER0, &HD_BIAS_32_LAYER1],
    },
    Model {
        weights: [&HD_WEIGHTS_16_LAYER0, &HD_WEIGHTS_16_LAYER1],
        biases: [&HD_BIAS_16_LAYER0, &HD_BIAS_16_LAYER1],
    },
    Model {
        weights: [&HD_WEIGHTS_8_LAYER0, &HD_WEIGHTS_8_LAYER1],
        biases: [&HD_BIAS_8_LAYER0, &HD_BIAS_8_LAYER1],
    },
];

const HD_MEAN: [[f32; 4]; 5] = [HD_MEAN_128, HD_MEAN_64, HD_MEAN_32, HD_MEAN_16, HD_MEAN_8];
const HD_STD: [[f32; 4]; 5] = [HD_STD_128, HD_STD_64, HD_STD_32, HD_STD_16, HD_STD_8];
const HD_THRESHOLDS: [f32; 5] = [0.5, 0.504_259_6, 0.5, 0.837_842_6, 0.804_758_55];
const SD_THRESHOLDS: [f32; 5] = [-1.0, 0.952574, 0.952574, 0.924142, 0.880797];

/// `av1_ml_predict_breakout` for GOOD speeds 1–3. The caller supplies the
/// winning NONE rate including its partition symbol.
pub(crate) fn predict(
    env: &crate::encode_sb::SbEncodeEnv<'_>,
    speed: i32,
    bsize: usize,
    rate: i32,
    dist: i64,
    source_variance: u32,
) -> bool {
    let index = match bsize {
        15 => 0,
        12 => 1,
        9 => 2,
        6 => 3,
        3 => 4,
        _ => return false,
    };
    let hd = env.frame_min_dim() >= 720;
    if !(1..=3).contains(&speed) || (hd && speed == 3) {
        return false;
    }
    let (model, threshold) = if hd {
        (&HD_MODELS[index], HD_THRESHOLDS[index])
    } else {
        (&SD_MODELS[index], SD_THRESHOLDS[index])
    };
    if threshold < 0.0 {
        return false;
    }
    let threshold = threshold * if env.bd > 8 { 1.05 } else { 1.0 };
    let logit = f64::from(threshold / (1.0 - threshold)).ln() as f32;
    let log2_area = 2 * (7 - index);
    let area = (1 << log2_area) as f32;
    let dc_q = i32::from(env.rows_y.dequant[0]) >> (env.bd - 8);
    let mut features = [
        (env.rdmult as f32 / 128.0 / 512.0 / area) * rate as f32,
        (dist.min(i64::from(i32::MAX)) >> log2_area) as f32,
        source_variance as f32,
        (dc_q * dc_q) as f32 / 256.0,
    ];
    if hd {
        for (i, feature) in features.iter_mut().enumerate() {
            *feature = (feature.ln_1p() - HD_MEAN[index][i]) / HD_STD[index][i];
        }
    }
    let mut score = [0.0];
    crate::cnn_partition::nn::nn_predict_dispatched(
        &features,
        &[model.biases[0].len()],
        &model.weights,
        &model.biases,
        1,
        true,
        &mut score,
    );
    score[0] >= logit
}
