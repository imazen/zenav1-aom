//! Configuration, request, telemetry, and error types for perceptual RDO.

use zenpsy_api::{MetricError, PreparePatchSession, PrepareReference};

use crate::key_frame::KeyFrameError;

/// Error returned by [`crate::psy_rdo::encode_key_frame_with_psy`].
#[derive(Debug)]
#[non_exhaustive]
pub enum PsyRdoError {
    /// Underlying key-frame encoding error (validation, limits, cancellation).
    Encode(KeyFrameError),
    /// Perceptual metric preparation or evaluation error.
    Metric(MetricError),
    /// Invalid perceptual RDO configuration.
    InvalidConfig(&'static str),
}

impl core::fmt::Display for PsyRdoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Encode(e) => write!(f, "key-frame encode failed: {e}"),
            Self::Metric(e) => write!(f, "perceptual metric failed: {e}"),
            Self::InvalidConfig(msg) => write!(f, "invalid psy RDO config: {msg}"),
        }
    }
}

impl std::error::Error for PsyRdoError {}

impl From<KeyFrameError> for PsyRdoError {
    fn from(e: KeyFrameError) -> Self {
        Self::Encode(e)
    }
}

/// Pixel format delivered to the perceptual metric for reference and
/// reconstructed frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PsyReconFormat {
    /// Automatically select the lowest-overhead format from each metric's
    /// [`zenpsy_api::Metric::preferred_input_format`] on 8-bit SDR BT.709 color
    /// inputs, falling back to [`Self::LinearRgbF32Planar`] for unspecified
    /// metrics, 10-/12-bit inputs, HDR transfers (PQ), wide-gamut or unknown
    /// primaries, and monochrome inputs.
    #[default]
    Auto,
    /// Planar `f32` linear RGB (zero-copy `PlanarView`, preferred for
    /// linear-light metrics).
    LinearRgbF32Planar,
    /// Interleaved packed `f32` linear RGB (`PixelView` `RgbF32`).
    LinearRgbF32Packed,
    /// Interleaved packed `u8` sRGB (`PixelView` `Rgb8`).
    SrgbU8Packed,
}

/// Configuration for perceptual RDO on AV1 key frames.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PsyRdoConfig {
    pub(super) iterations: usize,
    pub(super) lambda_strength: f64,
    pub(super) sb_q_strength: f64,
    pub(super) max_sb_delta_q: i32,
    pub(super) delta_q_res: i32,
    pub(super) max_rdmult_factor: f64,
    pub(super) rate_weight: f64,
    pub(super) base_q_recenter: bool,
    pub(super) patch_cdef_rdo: bool,
    pub(super) patch_lr_rdo: bool,
    pub(super) recon_format: PsyReconFormat,
    pub(super) patch_recon_format: Option<PsyReconFormat>,
    pub(super) score_key: Option<String>,
    pub(super) patch_score_key: Option<String>,
    pub(super) map_key: Option<String>,
}

impl Default for PsyRdoConfig {
    fn default() -> Self {
        Self {
            iterations: 3,
            lambda_strength: 0.50,
            sb_q_strength: 0.0,
            max_sb_delta_q: 12,
            delta_q_res: 4,
            max_rdmult_factor: 4.0,
            rate_weight: 1.0,
            base_q_recenter: true,
            patch_cdef_rdo: true,
            patch_lr_rdo: true,
            recon_format: PsyReconFormat::Auto,
            patch_recon_format: None,
            score_key: None,
            patch_score_key: None,
            map_key: None,
        }
    }
}

impl PsyRdoConfig {
    /// Construct a default perceptual RDO configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of Tier-2 closed-loop steering iterations (`0..=8`).
    #[must_use]
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set per-16×16 `rdmult` multiplier steering strength (`>= 0.0`).
    #[must_use]
    pub fn with_lambda_strength(mut self, strength: f64) -> Self {
        self.lambda_strength = strength;
        self
    }

    /// Set per-superblock delta-q steering strength (`>= 0.0`).
    #[must_use]
    pub fn with_sb_q_strength(mut self, strength: f64) -> Self {
        self.sb_q_strength = strength;
        self
    }

    /// Set maximum absolute per-SB qindex delta when `sb_q_strength > 0`.
    #[must_use]
    pub fn with_max_sb_delta_q(mut self, max_dq: i32) -> Self {
        self.max_sb_delta_q = max_dq;
        self
    }

    /// Set per-SB delta-q signaling resolution (`1`, `2`, `4`, or `8`; default `4`).
    #[must_use]
    pub fn with_delta_q_res(mut self, res: i32) -> Self {
        self.delta_q_res = res;
        self
    }

    /// Set maximum multiplicative per-16×16 `rdmult` factor (`[1/max, max]`; default `4.0`).
    #[must_use]
    pub fn with_max_rdmult_factor(mut self, max_factor: f64) -> Self {
        self.max_rdmult_factor = max_factor;
        self
    }

    /// Set conservative RD acceptance rate weight (`0.0` = distortion-only,
    /// `1.0` = default anti-Goodhart guard).
    #[must_use]
    pub fn with_rate_weight(mut self, weight: f64) -> Self {
        self.rate_weight = weight;
        self
    }

    /// Enable or disable closed-loop `base_qindex` iso-bitrate recentering.
    #[must_use]
    pub fn with_base_q_recenter(mut self, enable: bool) -> Self {
        self.base_q_recenter = enable;
        self
    }

    /// Enable or disable Tier-3 `PatchSession` CDEF refinement.
    #[must_use]
    pub fn with_patch_cdef_rdo(mut self, enable: bool) -> Self {
        self.patch_cdef_rdo = enable;
        self
    }

    /// Enable or disable Tier-3 `PatchSession` loop-restoration refinement.
    #[must_use]
    pub fn with_patch_lr_rdo(mut self, enable: bool) -> Self {
        self.patch_lr_rdo = enable;
        self
    }

    /// Choose the pixel representation supplied to the perceptual metric(s).
    ///
    /// Defaults to [`PsyReconFormat::Auto`], which resolves independently per
    /// attached metric slot via [`zenpsy_api::Metric::preferred_input_format`].
    /// Use [`Self::with_patch_recon_format`] to override the Tier-3 patch
    /// metric slot separately.
    #[must_use]
    pub fn with_recon_format(mut self, format: PsyReconFormat) -> Self {
        self.recon_format = format;
        self
    }

    /// Override the pixel representation supplied to the Tier-3 patch metric
    /// independently of [`Self::with_recon_format`].
    #[must_use]
    pub fn with_patch_recon_format(mut self, format: PsyReconFormat) -> Self {
        self.patch_recon_format = Some(format);
        self
    }

    /// Override the scalar score key read from the primary (Tier-2) metric
    /// instead of [`zenpsy_api::EvaluationRef::rdo_score`].
    ///
    /// Also applies to Tier-3 when no separate primary metric or
    /// [`Self::with_patch_score_key`] is set.
    #[must_use]
    pub fn with_score_key(mut self, key: impl Into<String>) -> Self {
        self.score_key = Some(key.into());
        self
    }

    /// Override the scalar score key read from the Tier-3 patch metric
    /// independently of [`Self::with_score_key`].
    ///
    /// When unset on a heterogeneous Tier-2 + Tier-3 request, Tier-3 selects
    /// its scalar via [`zenpsy_api::EvaluationRef::rdo_score`].
    #[must_use]
    pub fn with_patch_score_key(mut self, key: impl Into<String>) -> Self {
        self.patch_score_key = Some(key.into());
        self
    }

    /// Override the spatial map key read from metric evaluations.
    #[must_use]
    pub fn with_map_key(mut self, key: impl Into<String>) -> Self {
        self.map_key = Some(key.into());
        self
    }

    /// Maximum Tier-2 refinement passes after the stock baseline pass.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Per-16×16 `rdmult` multiplier steering strength.
    #[must_use]
    pub const fn lambda_strength(&self) -> f64 {
        self.lambda_strength
    }

    /// Per-superblock delta-q steering strength.
    #[must_use]
    pub const fn sb_q_strength(&self) -> f64 {
        self.sb_q_strength
    }

    /// Maximum absolute per-SB qindex delta from `base_qindex`.
    #[must_use]
    pub const fn max_sb_delta_q(&self) -> i32 {
        self.max_sb_delta_q
    }

    /// Per-SB delta-q signaling resolution (`1`, `2`, `4`, or `8`).
    #[must_use]
    pub const fn delta_q_res(&self) -> i32 {
        self.delta_q_res
    }

    /// Maximum multiplicative per-16×16 `rdmult` factor (`[1/max, max]`).
    #[must_use]
    pub const fn max_rdmult_factor(&self) -> f64 {
        self.max_rdmult_factor
    }

    /// Rate penalty weight for conservative RD iteration acceptance.
    #[must_use]
    pub const fn rate_weight(&self) -> f64 {
        self.rate_weight
    }

    /// Whether closed-loop `base_qindex` iso-bitrate recentering is enabled.
    #[must_use]
    pub const fn base_q_recenter(&self) -> bool {
        self.base_q_recenter
    }

    /// Whether Tier-3 `PatchSession` CDEF strength refinement is enabled.
    #[must_use]
    pub const fn patch_cdef_rdo(&self) -> bool {
        self.patch_cdef_rdo
    }

    /// Whether Tier-3 `PatchSession` loop-restoration refinement is enabled.
    #[must_use]
    pub const fn patch_lr_rdo(&self) -> bool {
        self.patch_lr_rdo
    }

    /// Pixel format supplied to the perceptual metric(s).
    #[must_use]
    pub const fn recon_format(&self) -> PsyReconFormat {
        self.recon_format
    }

    /// Explicit pixel format override for the Tier-3 patch metric, if set.
    #[must_use]
    pub const fn patch_recon_format(&self) -> Option<PsyReconFormat> {
        self.patch_recon_format
    }

    /// Explicit scalar score key for the primary metric, if set.
    #[must_use]
    pub fn score_key(&self) -> Option<&str> {
        self.score_key.as_deref()
    }

    /// Explicit scalar score key for the Tier-3 patch metric, if set.
    #[must_use]
    pub fn patch_score_key(&self) -> Option<&str> {
        self.patch_score_key.as_deref()
    }

    /// Explicit spatial map key, if set.
    #[must_use]
    pub fn map_key(&self) -> Option<&str> {
        self.map_key.as_deref()
    }

    pub(super) fn validate(&self) -> Result<(), PsyRdoError> {
        if self.iterations > 8 {
            return Err(PsyRdoError::InvalidConfig("iterations must be in 0..=8"));
        }
        if !self.lambda_strength.is_finite() || self.lambda_strength < 0.0 {
            return Err(PsyRdoError::InvalidConfig(
                "lambda_strength must be finite >= 0",
            ));
        }
        if !self.sb_q_strength.is_finite() || self.sb_q_strength < 0.0 {
            return Err(PsyRdoError::InvalidConfig(
                "sb_q_strength must be finite >= 0",
            ));
        }
        if !(0..=127).contains(&self.max_sb_delta_q) {
            return Err(PsyRdoError::InvalidConfig(
                "max_sb_delta_q must be in 0..=127",
            ));
        }
        if !self.max_rdmult_factor.is_finite() || self.max_rdmult_factor < 1.0 {
            return Err(PsyRdoError::InvalidConfig(
                "max_rdmult_factor must be finite >= 1",
            ));
        }
        if !self.rate_weight.is_finite() || self.rate_weight < 0.0 {
            return Err(PsyRdoError::InvalidConfig(
                "rate_weight must be finite >= 0",
            ));
        }
        if !matches!(self.delta_q_res, 1 | 2 | 4 | 8) {
            return Err(PsyRdoError::InvalidConfig(
                "delta_q_res must be 1, 2, 4, or 8",
            ));
        }
        Ok(())
    }
}

/// Summary telemetry from a perceptual RDO encode.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct PsyRdoStats {
    /// Number of Tier-2 refinement iterations executed (excluding baseline).
    pub iterations_run: usize,
    /// Whether Tier-2 stopped early due to convergence or RD rejection.
    pub early_stopped: bool,
    /// Lower-is-better perceptual loss of the stock baseline pass (if a metric ran).
    ///
    /// For Tier-2 requests this is the primary metric's iteration-0 loss. For
    /// standalone Tier-3 requests where CDEF refinement ran on a frame that
    /// also runs loop restoration, this is an estimate (`final_loss` plus the
    /// refined stage delta(s)); inspect `cdef_baseline_loss`/`cdef_final_loss`
    /// and `lr_baseline_loss`/`lr_final_loss` for exact per-stage measurements.
    pub baseline_loss: Option<f64>,
    /// Lower-is-better perceptual loss of the shipped decoded pass (if a metric ran).
    pub final_loss: Option<f64>,
    /// Encoded bitstream size of the stock baseline pass in bytes (for
    /// standalone Tier-3 single-pass encodes, equals `final_bytes`).
    pub baseline_bytes: usize,
    /// Encoded bitstream size of the shipped pass in bytes.
    pub final_bytes: usize,
    /// Effective frame `base_qindex` of the shipped pass.
    pub base_qindex_used: i32,
    /// Minimum per-SB qindex across the shipped frame.
    pub sb_qindex_min: i32,
    /// Maximum per-SB qindex across the shipped frame.
    pub sb_qindex_max: i32,
    /// Number of 64×64 CDEF filter blocks changed by Tier-3 patch RDO.
    pub cdef_blocks_changed: usize,
    /// Number of luma loop-restoration units changed by Tier-3 patch RDO.
    pub lr_units_changed: usize,
    /// Exact patch-metric loss immediately before Tier-3 CDEF refinement, if it ran.
    pub cdef_baseline_loss: Option<f64>,
    /// Exact patch-metric loss immediately after Tier-3 CDEF refinement, if it ran.
    pub cdef_final_loss: Option<f64>,
    /// Exact patch-metric loss immediately before Tier-3 LR refinement, if it ran.
    pub lr_baseline_loss: Option<f64>,
    /// Exact patch-metric loss immediately after Tier-3 LR refinement, if it ran.
    pub lr_final_loss: Option<f64>,
}

/// Encoded AV1 key-frame temporal unit paired with [`PsyRdoStats`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct EncodedKeyFrameWithPsy {
    pub(super) unit: Vec<u8>,
    pub(super) stats: PsyRdoStats,
}

impl EncodedKeyFrameWithPsy {
    /// Borrow the encoded AV1 temporal unit bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.unit
    }

    /// Consume and return the encoded AV1 temporal unit bytes.
    #[must_use]
    pub fn into_data(self) -> Vec<u8> {
        self.unit
    }

    /// Borrow the perceptual RDO telemetry.
    #[must_use]
    pub fn stats(&self) -> &PsyRdoStats {
        &self.stats
    }
}

/// Marker type for an omitted Tier-2 or Tier-3 metric slot in [`PsyRdoRequest`].
#[derive(Clone, Copy, Debug)]
pub struct NoMetric(());

/// Composable perceptual RDO request binding a [`PsyRdoConfig`] with optional
/// Tier-2 primary (`PrepareReference`) and/or Tier-3 patch (`PreparePatchSession`)
/// metrics.
pub struct PsyRdoRequest<'a, M = NoMetric, P = NoMetric> {
    pub(super) config: &'a PsyRdoConfig,
    pub(super) primary: Option<&'a M>,
    pub(super) patch: Option<&'a P>,
}

impl<'a> PsyRdoRequest<'a, NoMetric, NoMetric> {
    /// Create a request holding `config` with neither Tier-2 nor Tier-3 attached yet.
    #[must_use]
    pub fn new(config: &'a PsyRdoConfig) -> Self {
        Self {
            config,
            primary: None,
            patch: None,
        }
    }
}

impl<'a, M, P> PsyRdoRequest<'a, M, P> {
    /// Attach a Tier-2 full-frame [`PrepareReference`] metric for spatial
    /// `rdmult` / delta-q steering.
    #[must_use]
    pub fn with_primary<M2: PrepareReference>(self, primary: &'a M2) -> PsyRdoRequest<'a, M2, P> {
        PsyRdoRequest {
            config: self.config,
            primary: Some(primary),
            patch: self.patch,
        }
    }

    /// Attach a Tier-3 [`PreparePatchSession`] metric for CDEF and loop
    /// restoration refinement.
    #[must_use]
    pub fn with_patch_metric<P2: PrepareReference>(self, patch: &'a P2) -> PsyRdoRequest<'a, M, P2>
    where
        P2::Prepared: PreparePatchSession,
    {
        PsyRdoRequest {
            config: self.config,
            primary: self.primary,
            patch: Some(patch),
        }
    }
}
