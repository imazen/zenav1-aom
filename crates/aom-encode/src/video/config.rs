use std::num::NonZeroU32;

use crate::key_frame::{ColorDescription, KeyFrameConfig};

/// Settings shared by the low-delay and lookahead GOOD video encoders.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GoodVideoConfig {
    pub(super) frame: KeyFrameConfig,
    pub(super) frame_rate: f64,
    pub(super) frame_limit: Option<NonZeroU32>,
    pub(super) fast_decode: bool,
}

impl GoodVideoConfig {
    /// Configure a single-tile video stream at constant quality (CQ 1–63).
    /// Defaults to 4:2:0, 30 fps, GOOD speed 3, 128×128 superblocks, CDEF
    /// and loop restoration. Both encoders validate the settings at creation.
    pub fn new(width: usize, height: usize, bit_depth: u8, cq_level: i32) -> Self {
        let mut frame =
            KeyFrameConfig::allintra_speed0(width, height, bit_depth, false, 1, 1, cq_level);
        frame.usage = 0;
        frame.cpu_used = 3;
        frame.sb_size_128 = true;
        frame.enable_cdef = true;
        frame.enable_restoration = true;
        Self {
            frame,
            frame_rate: 30.0,
            frame_limit: None,
            fast_decode: false,
        }
    }

    /// Set the GOOD speed. Low-delay supports 0–3 and lookahead supports 1–3.
    pub fn with_speed(mut self, speed: i32) -> Self {
        self.frame.cpu_used = speed;
        self
    }

    /// Set the nominal frame rate in frames per second.
    pub fn with_frame_rate(mut self, frames_per_second: f64) -> Self {
        self.frame_rate = frames_per_second;
        self
    }

    /// Set the displayed frame count when known so the last group uses its
    /// exact length.
    pub fn with_frame_limit(mut self, limit: Option<NonZeroU32>) -> Self {
        self.frame_limit = limit;
        self
    }

    /// Request libaom's low-complexity decode tuning. It takes effect at GOOD
    /// speeds 1–3 with a 608–1080 pixel short edge and sharpness other than 3.
    pub fn with_fast_decode(mut self, enabled: bool) -> Self {
        self.fast_decode = enabled;
        self
    }

    /// Choose chroma subsampling shifts. Use `None` for monochrome, `(1, 1)`
    /// for 4:2:0, `(1, 0)` for 4:2:2, or `(0, 0)` for 4:4:4.
    pub fn with_chroma_sampling(mut self, subsampling: Option<(usize, usize)>) -> Self {
        self.frame.monochrome = subsampling.is_none();
        (self.frame.ss_x, self.frame.ss_y) = subsampling.unwrap_or((1, 1));
        self
    }

    /// Set the signaled CICP color description and pixel range.
    pub fn with_color(mut self, color: ColorDescription) -> Self {
        self.frame.color = color;
        self
    }

    /// Set libaom sharpness (0–7).
    pub fn with_sharpness(mut self, sharpness: i32) -> Self {
        self.frame.quality.sharpness = sharpness;
        self
    }

    /// Enable or disable the constrained directional enhancement filter.
    pub fn with_cdef(mut self, enabled: bool) -> Self {
        self.frame.enable_cdef = enabled;
        self
    }

    /// Enable or disable loop restoration.
    pub fn with_loop_restoration(mut self, enabled: bool) -> Self {
        self.frame.enable_restoration = enabled;
        self
    }

    /// Select 128×128 superblocks when enabled, or 64×64 otherwise.
    pub fn with_128x128_superblocks(mut self, enabled: bool) -> Self {
        self.frame.sb_size_128 = enabled;
        self
    }

    /// Enable or disable palette search for screen content.
    pub fn with_palette(mut self, enabled: bool) -> Self {
        self.frame.enable_palette = enabled;
        self
    }

    /// Enable or disable intra-block copy for screen-content keyframes.
    pub fn with_intrabc(mut self, enabled: bool) -> Self {
        self.frame.enable_intrabc = enabled;
        self
    }

    /// Enable or disable the intra edge filter.
    pub fn with_intra_edge_filter(mut self, enabled: bool) -> Self {
        self.frame.tools.enable_intra_edge_filter = enabled;
        self
    }

    /// Enable or disable filter intra prediction.
    pub fn with_filter_intra(mut self, enabled: bool) -> Self {
        self.frame.tools.enable_filter_intra = enabled;
        self
    }

    /// Restrict coding to the reduced transform type set.
    pub fn with_reduced_transform_set(mut self, enabled: bool) -> Self {
        self.frame.tools.reduced_tx_type_set = enabled;
        self
    }

    /// Set the entropy CDF update mode. Use 1 to update on every frame or
    /// 2 to update selectively.
    pub fn with_cdf_update_mode(mut self, mode: u32) -> Self {
        self.frame.tools.cdf_update_mode = mode;
        self
    }
}
