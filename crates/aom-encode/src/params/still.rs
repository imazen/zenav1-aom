use std::borrow::Cow;

use whereat::{At, at};
use zencodec::encode::{
    DecodeComplexity, DecodeComplexityError, DecodeComplexityOption, Effort, EffortError,
    EffortSupport, EncodeCapabilities, EncodeDeclaration, EncodeJob, EncodeOutput, EncodeParams,
    EncodeParamsError, Encoder, EncoderConfig, Fidelity, FidelityTargetError, OperatingPoint,
    Unsupported,
};
use zencodec::errors::{CategorizedError, InternalKind, LimitKind, RequestError, ResourceError};
use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics, ResourceEstimate};
use zencodec::{
    CodecError, ErrorCategory, ImageFormat, LimitExceeded, Metadata, ResourceLimits, SharedPulse,
    UnsupportedOperation,
};
use zenpixels::{PixelFormat, PixelView};

use super::{
    ALLINTRA_MAX_SPEED as MAX_SPEED, AV1_OBU, STILL_DECODE_OPTIONS, apply_still_filters,
    effective_fidelity, native_cq, resolve, select_speed,
};
use crate::key_frame::{EncodeConfig, EncodeLimits, KeyFrameConfig, KeyFrameError};
use crate::pixels::{encode_pixels_with, packed_config};

const DEFAULT_CQ: i32 = 30;
static PIXEL_FORMATS: &[PixelFormat] = &[
    PixelFormat::RGB8_SRGB,
    PixelFormat::BGR8_SRGB,
    PixelFormat::GRAY8_SRGB,
];
const CAPABILITIES: EncodeCapabilities = EncodeCapabilities::EMPTY
    .with_lossless(true)
    .with_lossy(true)
    .with_native_gray(true)
    .with_quality_range(1.0, 63.0)
    .with_stop(true)
    .with_enforces_max_memory(true)
    .with_effort_range(0, MAX_SPEED);

/// A zencodec still encoder for packed sRGB8 and gray8, producing raw AV1 OBUs.
///
/// AV1's identity matrix carries the samples on G, B and R planes. The
/// adapter repacks the input rows without applying a color transform.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct StillConfig {
    frame: KeyFrameConfig,
    decode_complexity: DecodeComplexity,
}

impl Default for StillConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl StillConfig {
    /// Start at ALLINTRA speed 0 and CQ 30.
    pub fn new() -> Self {
        Self {
            frame: KeyFrameConfig::allintra_speed0(1, 1, 8, false, 0, 0, DEFAULT_CQ),
            decode_complexity: DecodeComplexity::Normal,
        }
    }

    /// Enable CDEF for the Normal and Fast decode profiles.
    pub fn with_cdef(mut self, enabled: bool) -> Self {
        self.frame.enable_cdef = enabled;
        self
    }

    /// Enable loop restoration for the Normal profile at speeds 0–4.
    pub fn with_loop_restoration(mut self, enabled: bool) -> Self {
        self.frame.enable_restoration = enabled;
        self
    }

    fn frame(
        &self,
        width: u32,
        height: u32,
        format: &PixelFormat,
    ) -> Result<KeyFrameConfig, At<CodecError>> {
        if !PIXEL_FORMATS.contains(format) {
            return Err(unsupported(UnsupportedOperation::PixelFormat));
        }
        packed_config(self.frame, width, height, format).map_err(native_error)
    }

    fn configured_frame(
        &self,
        width: u32,
        height: u32,
        format: &PixelFormat,
    ) -> Result<KeyFrameConfig, At<CodecError>> {
        let frame = self.frame(width, height, format)?;
        validate_profile(frame, self.decode_complexity).map_err(native_error)
    }

    fn point(
        &self,
        params: &EncodeParams,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        if image.frame_count() != 1 {
            return Err(EncodeParamsError::Codec(Box::new(unsupported(
                UnsupportedOperation::AnimationEncode,
            ))));
        }
        let mut frame = self
            .frame(image.width(), image.height(), image.pixel_format())
            .map_err(|error| EncodeParamsError::Codec(Box::new(error)))?;
        let point = resolve(&mut frame, None, self.decode_complexity, params)?;
        validate_profile(frame, point.effective_decode_complexity())
            .map_err(|error| EncodeParamsError::Codec(Box::new(whereat::at!(error))))?;
        Ok(point)
    }
}

impl EncoderConfig for StillConfig {
    type Error = At<CodecError>;
    type Job = StillJob;

    fn format() -> ImageFormat {
        AV1_OBU
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        PIXEL_FORMATS
    }

    fn capabilities() -> &'static EncodeCapabilities {
        &CAPABILITIES
    }

    fn with_fidelity(mut self, fidelity: Fidelity) -> Self {
        self.frame.cq_level = native_cq(fidelity, false).unwrap_or(DEFAULT_CQ);
        self
    }

    fn try_with_fidelity(mut self, fidelity: Fidelity) -> Result<Self, FidelityTargetError> {
        self.frame.cq_level = native_cq(fidelity, false)?;
        Ok(self)
    }

    fn resolved_target_fidelity(&self) -> Option<Fidelity> {
        Some(effective_fidelity(self.frame.cq_level))
    }

    fn with_generic_effort(mut self, effort: i32) -> Self {
        self.frame.cpu_used = MAX_SPEED - effort.clamp(0, MAX_SPEED);
        self
    }

    fn generic_effort(&self) -> Option<i32> {
        Some(MAX_SPEED - self.frame.cpu_used)
    }

    fn try_with_effort(mut self, effort: Effort) -> Result<Self, EffortError> {
        self.frame.cpu_used = select_speed(effort, MAX_SPEED, Default::default(), &mut Vec::new())?;
        Ok(self)
    }

    fn effort(&self) -> Option<Effort> {
        Some(Effort::CodecSpecific(self.frame.cpu_used))
    }

    fn supported_efforts(&self) -> EffortSupport {
        EffortSupport::new(
            (0..=MAX_SPEED)
                .rev()
                .map(|speed| {
                    zencodec::encode::EffortStep::new(Effort::CodecSpecific(speed), "AV1 speed")
                        .with_native_effort(speed)
                })
                .collect::<Vec<_>>(),
        )
        .with_native_range([0, MAX_SPEED])
    }

    fn try_with_decode_complexity(
        mut self,
        tier: DecodeComplexity,
    ) -> Result<Self, DecodeComplexityError> {
        self.decode_complexity = STILL_DECODE_OPTIONS
            .iter()
            .find(|option| option.matches(tier))
            .ok_or(DecodeComplexityError::Unsupported)?
            .tier();
        Ok(self)
    }

    fn decode_complexity(&self) -> Option<DecodeComplexity> {
        Some(self.decode_complexity)
    }

    fn supported_decode_complexities(&self) -> Cow<'static, [DecodeComplexityOption]> {
        Cow::Borrowed(STILL_DECODE_OPTIONS)
    }

    fn try_with_params(mut self, params: &EncodeParams) -> Result<Self, EncodeParamsError> {
        let point = resolve(&mut self.frame, None, self.decode_complexity, params)?;
        self.decode_complexity = point.effective_decode_complexity();
        validate_profile(self.frame, self.decode_complexity)
            .map_err(|error| EncodeParamsError::Codec(Box::new(whereat::at!(error))))?;
        Ok(self)
    }

    fn try_resolve_operating_point(
        &self,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        self.point(&EncodeParams::new(), image)
    }

    fn try_resolve_operating_point_with(
        &self,
        params: &EncodeParams,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        self.point(params, image)
    }

    fn estimate_encode_resources(
        &self,
        image: &ImageCharacteristics,
        _: &ComputeEnvironment,
    ) -> ResourceEstimate {
        let estimate = ResourceEstimate::unknown();
        self.configured_frame(image.width(), image.height(), image.pixel_format())
            .map_or(estimate, |frame| {
                estimate.with_peak_memory_bytes_est(peak_memory(&frame))
            })
    }

    fn job(self) -> StillJob {
        StillJob {
            config: self,
            limits: ResourceLimits::default(),
            pulse: SharedPulse::default(),
        }
    }
}

/// A one-shot AV1 still job.
#[non_exhaustive]
pub struct StillJob {
    config: StillConfig,
    limits: ResourceLimits,
    pulse: SharedPulse,
}

impl EncodeJob for StillJob {
    type Error = At<CodecError>;
    type Enc = Self;
    type RowEnc = Unsupported<Self::Error>;
    type AnimationFrameEnc = Unsupported<Self::Error>;

    fn with_pulse(mut self, pulse: SharedPulse) -> Self {
        self.pulse = pulse;
        self
    }

    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    fn resource_limits(&self) -> Option<ResourceLimits> {
        Some(self.limits)
    }

    fn with_unfiltered_metadata(self, _: Metadata) -> Self {
        self
    }

    fn encoder(self) -> Result<Self::Enc, Self::Error> {
        Ok(self)
    }

    fn row_encoder(self, _: &EncodeDeclaration) -> Result<Self::RowEnc, Self::Error> {
        Err(unsupported(UnsupportedOperation::RowLevelEncode))
    }

    fn animation_frame_encoder(self) -> Result<Self::AnimationFrameEnc, Self::Error> {
        Err(unsupported(UnsupportedOperation::AnimationEncode))
    }
}

impl Encoder for StillJob {
    type Error = At<CodecError>;

    fn reject(op: UnsupportedOperation) -> Self::Error {
        unsupported(op)
    }

    fn encode(self, pixels: PixelView<'_>) -> Result<EncodeOutput, Self::Error> {
        let width = pixels.width();
        let height = pixels.height();
        let cfg = self
            .config
            .configured_frame(width, height, pixels.format())?;
        let count = u64::from(width) * u64::from(height);
        self.limits
            .check_dimensions(width, height)
            .map_err(limit_error)?;
        self.limits.check_frames(1).map_err(limit_error)?;
        self.limits.check_total_pixels(count).map_err(limit_error)?;
        self.limits
            .check_memory(peak_memory(&cfg))
            .map_err(limit_error)?;

        let mut limits = EncodeLimits::new();
        limits.max_memory_bytes = self.limits.max_memory_bytes;
        let opts = EncodeConfig::new()
            .with_pulse(&self.pulse)
            .with_limits(limits);
        let obu = encode_pixels_with(&pixels, &cfg, &opts)
            .map_err(|error| error.map_error(native_codec_error))?;
        self.limits
            .check_output_size(obu.len() as u64)
            .map_err(limit_error)?;
        Ok(EncodeOutput::new(obu, AV1_OBU))
    }
}

fn validate_profile(
    mut frame: KeyFrameConfig,
    tier: DecodeComplexity,
) -> Result<KeyFrameConfig, KeyFrameError> {
    apply_still_filters(&mut frame, tier);
    frame.validate_configuration()?;
    Ok(frame)
}

fn peak_memory(frame: &KeyFrameConfig) -> u64 {
    frame
        .estimate()
        .peak_memory_bytes
        .saturating_add(frame.width as u64 * frame.height as u64 * frame.num_planes() as u64 * 2)
}

fn unsupported(op: UnsupportedOperation) -> At<CodecError> {
    at!(CodecError::from_parts(
        Some("zenav1-aom"),
        op.category(),
        Box::new(op)
    ))
}

fn limit_error(error: LimitExceeded) -> At<CodecError> {
    at!(CodecError::from_parts(
        Some("zenav1-aom"),
        error.category(),
        Box::new(error)
    ))
}

fn native_error(error: KeyFrameError) -> At<CodecError> {
    at!(native_codec_error(error))
}

fn native_codec_error(error: KeyFrameError) -> CodecError {
    let category = match &error {
        KeyFrameError::Unsupported(_) => {
            RequestError::Invalid(zencodec::errors::InvalidKind::Parameters).into()
        }
        KeyFrameError::PlaneSize { .. }
        | KeyFrameError::PlaneStride { .. }
        | KeyFrameError::SampleRange { .. } => zencodec::errors::InvalidKind::Buffer.into(),
        KeyFrameError::AllocFailed { .. } => ResourceError::OutOfMemory.into(),
        KeyFrameError::Cancelled(reason) => (*reason).into(),
        KeyFrameError::InternalInvariant(_) => ErrorCategory::Internal(InternalKind::Bug),
        KeyFrameError::LimitExceeded { what, .. } => {
            let kind = match *what {
                "width" => LimitKind::Width,
                "height" => LimitKind::Height,
                "pixels" => LimitKind::Pixels,
                _ => LimitKind::Memory,
            };
            ResourceError::Limits(kind).into()
        }
    };
    CodecError::from_parts(Some("zenav1-aom"), category, Box::new(error))
}
