use std::num::NonZeroU32;

use crate::key_frame::{ColorDescription, KeyFrameConfig, KeyFrameError};

/// Settings shared by the low-delay and lookahead GOOD video encoders.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GoodVideoConfig {
    pub(super) frame: KeyFrameConfig,
    pub(super) frame_rate: f64,
    pub(super) frame_limit: Option<NonZeroU32>,
    pub(super) fast_decode: bool,
    #[cfg(feature = "zencodec")]
    pub(super) fastest_decode: bool,
}

impl GoodVideoConfig {
    /// Derive the fixed format of a GOOD stream from its first zenpixels frame.
    #[cfg(feature = "zenpixels")]
    pub fn from_planar(
        pixels: &zenpixels::PlanarView<'_>,
        cq: i32,
    ) -> Result<Self, whereat::At<KeyFrameError>> {
        let frame = KeyFrameConfig::from_planar(pixels, cq)?;
        let config = Self::new(frame.width, frame.height, frame.bit_depth, cq)
            .with_chroma_sampling((!frame.monochrome).then_some((frame.ss_x, frame.ss_y)))
            .with_color(frame.color);
        config.validate().map_err(|err| whereat::at!(err))?;
        Ok(config)
    }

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
            #[cfg(feature = "zencodec")]
            fastest_decode: false,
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

    /// Apply a zencodec request for GOOD encoding. Lookahead requires speed 1–3.
    #[cfg(feature = "zencodec")]
    pub fn try_with_params(
        self,
        params: &zencodec::encode::EncodeParams,
    ) -> Result<Self, zencodec::encode::EncodeParamsError> {
        self.try_resolve_operating_point(params)
            .map(|(config, _)| config)
    }

    /// Apply a zencodec request and report its effective speed, CQ and decode tier.
    ///
    /// Fast requires eligibility for libaom's GOOD low-complexity tuning.
    /// Fastest disables loop restoration and CDEF, and uses the GOOD tuning
    /// where eligible.
    #[cfg(feature = "zencodec")]
    pub fn try_resolve_operating_point(
        mut self,
        params: &zencodec::encode::EncodeParams,
    ) -> Result<(Self, zencodec::encode::OperatingPoint), zencodec::encode::EncodeParamsError> {
        use zencodec::encode::DecodeComplexity;

        let inherited = if self.fastest_decode {
            DecodeComplexity::Fastest
        } else {
            DecodeComplexity::Normal
        };
        let point = crate::params::resolve(
            &mut self.frame,
            Some(&mut self.fast_decode),
            inherited,
            params,
        )?;
        self.fastest_decode = point.effective_decode_complexity() == DecodeComplexity::Fastest;
        self.validate().map_err(|error| {
            zencodec::encode::EncodeParamsError::Codec(Box::new(whereat::at!(error)))
        })?;
        Ok((self, point))
    }

    pub(super) fn validate(&self) -> Result<Option<i32>, KeyFrameError> {
        self.frame.validate_frame_parameters()?;
        if !(0..=3).contains(&self.frame.cpu_used) {
            return Err(KeyFrameError::Unsupported(
                "GOOD video speed must be 0 through 3",
            ));
        }
        if !self.frame_rate.is_finite() || self.frame_rate <= 0.0 {
            return Err(KeyFrameError::Unsupported(
                "video fps must be positive and finite",
            ));
        }
        let tiles = self.frame.derive_tiles()?;
        if tiles.rows != 1 || tiles.cols != 1 {
            return Err(KeyFrameError::Unsupported(
                "GOOD video requires a single tile",
            ));
        }
        if self.frame.cq_level == 0 {
            return Err(KeyFrameError::Unsupported(
                "GOOD video requires a CQ level from 1 through 63",
            ));
        }
        self.frame_limit
            .map(|limit| i32::try_from(limit.get()))
            .transpose()
            .map_err(|_| KeyFrameError::Unsupported("video frame limit"))
    }
}
