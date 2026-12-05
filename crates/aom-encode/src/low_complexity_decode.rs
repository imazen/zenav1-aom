//! GOOD-mode low-complexity decode overrides in libaom 3.15.
//!
//! Eligibility uses the configured dimensions (`av1_cx_iface.c`). The
//! per-frame overrides then use the current coded dimensions and GOP state
//! (`set_good_speed_features_lc_dec_*` in `speed_features.c`).

use crate::rd::{EncMode, FrameUpdateType};
use crate::ref_gop::FrameType;

/// An enabled low-complexity decode mode for a supported encoder configuration.
#[derive(Clone, Copy, Debug)]
pub struct LowComplexityDecode {
    speed: i32,
}

impl LowComplexityDecode {
    /// Match libaom's configuration gate. Frame-size-specific overrides have
    /// their own bounds because an encoder can change coded size midstream.
    pub fn for_encoder(
        requested: bool,
        mode: EncMode,
        speed: i32,
        width: usize,
        height: usize,
        sharpness: u8,
    ) -> Option<Self> {
        (requested
            && mode == EncMode::Good
            && (1..=3).contains(&speed)
            && (608..=1080).contains(&width.min(height))
            && sharpness != 3)
            .then_some(Self { speed })
    }

    /// Resolve the per-frame changes to the ordinary GOOD speed features.
    pub fn for_frame(
        self,
        width: usize,
        height: usize,
        frame_type: FrameType,
        update_type: FrameUpdateType,
        pyramid_level: u8,
    ) -> FrameOverrides {
        let overlay = matches!(
            update_type,
            FrameUpdateType::Overlay | FrameUpdateType::IntnlOverlay
        );
        let vertical = width < height;
        let min_short_edge = if vertical { 608 } else { 720 };
        let hd = (min_short_edge..=1080)
            .contains(&width.min(height))
            .then(|| {
                let intra = matches!(frame_type, FrameType::Key | FrameType::IntraOnly);
                let boosted =
                    intra || matches!(update_type, FrameUpdateType::Arf | FrameUpdateType::Gf);
                HdOverrides {
                    disable_global_motion_search: vertical
                        && (overlay || update_type == FrameUpdateType::Lf),
                    global_motion_error_advantage_level: if vertical { 1 } else { 2 },
                    reference_frame_mvs_level: if vertical { 2 } else { 1 },
                    adaptive_cdef_mode: 1,
                    dual_sgr_penalty_level: if boosted { 1 } else { 3 },
                    switchable_restoration_bias_level: vertical.then_some(1),
                    skip_loop_filter_using_error: !overlay && pyramid_level > 1,
                    split_partition_penalty_level: if intra {
                        SplitPartitionPenalty::Off
                    } else if self.speed == 1 {
                        SplitPartitionPenalty::Strong
                    } else {
                        SplitPartitionPenalty::Mild
                    },
                    restoration_unit_size: vertical.then_some(128),
                    motion_mode_bias_pct: [2.5, 1.5, 2.0],
                }
            });
        FrameOverrides {
            use_more_sharp_interp: false,
            adaptive_luma_filter_skip: !overlay,
            weighted_chroma_distortion: self.speed == 3,
            hd,
        }
    }
}

/// Overrides applied at every coded size once the mode is enabled.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct FrameOverrides {
    /// Suppress the bias toward sharper interpolation filters.
    pub use_more_sharp_interp: bool,
    /// Evaluate bypassing luma deblocking when its distortion gain is small.
    pub adaptive_luma_filter_skip: bool,
    /// Weight chroma distortion and SSE by 15/16 in inter RD search.
    pub weighted_chroma_distortion: bool,
    /// Changes specific to the HD size bands.
    pub hd: Option<HdOverrides>,
}

/// Additional overrides for coded frames in the supported HD size bands.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct HdOverrides {
    /// Force global-motion search off when true.
    pub disable_global_motion_search: bool,
    /// Global-motion error-advantage threshold preset.
    pub global_motion_error_advantage_level: i32,
    /// Reference-frame motion-vector restriction preset.
    pub reference_frame_mvs_level: i32,
    /// Adaptive CDEF strength preset.
    pub adaptive_cdef_mode: i32,
    /// Rate penalty level for dual SGR restoration.
    pub dual_sgr_penalty_level: i32,
    /// Bias for switchable loop restoration, when overridden.
    pub switchable_restoration_bias_level: Option<i32>,
    /// Use filter error to decide whether to skip deblocking.
    pub skip_loop_filter_using_error: bool,
    /// Rate-distortion penalty preset for a split partition.
    pub split_partition_penalty_level: SplitPartitionPenalty,
    /// Fix both restoration unit size bounds to this size when present.
    pub restoration_unit_size: Option<i32>,
    /// Bias in percentage points for warp, OBMC, and global motion.
    pub motion_mode_bias_pct: [f32; 3],
}

impl HdOverrides {
    pub(crate) fn apply_restoration(self, sf: &mut aom_dsp::restore::pick::LrSearchSf) {
        sf.dual_sgr_penalty_level = self.dual_sgr_penalty_level;
        if let Some(level) = self.switchable_restoration_bias_level {
            sf.switchable_lr_with_bias_level = level;
        }
        if let Some(size) = self.restoration_unit_size {
            sf.min_lr_unit_size = size;
            sf.max_lr_unit_size = size;
        }
    }
}

/// `get_split_partition_penalty` (partition_search.c).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum SplitPartitionPenalty {
    /// Use the raw rate-distortion cost.
    Off = 0,
    /// The smaller penalty used at speeds 2 and 3.
    Mild = 1,
    /// The stronger penalty used at speed 1.
    Strong = 2,
}

impl SplitPartitionPenalty {
    /// Bias the cost used to compare SPLIT with its alternatives. The caller
    /// retains the raw statistics if SPLIT wins.
    pub fn comparison_cost(self, bsize: usize, cost: i64) -> i64 {
        let factors = match self {
            Self::Off => return cost,
            Self::Mild => [1.080, 1.040, 1.020, 1.010, 1.000],
            Self::Strong => [1.100, 1.075, 1.050, 1.025, 1.000],
        };
        let index = match bsize {
            3 => 0,  // 8x8
            6 => 1,  // 16x16
            9 => 2,  // 32x32
            12 => 3, // 64x64
            15 => 4, // 128x128
            _ => unreachable!("PARTITION_SPLIT requires a square block of at least 8x8"),
        };
        (cost as f64 * factors[index]) as i64
    }
}
