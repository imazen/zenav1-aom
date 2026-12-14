//! Native AV1 parameter resolution for zencodec.

use zencodec::ImageFormat;
use zencodec::advanced::ImageFormatDefinition;
use zencodec::encode::{
    ConflictPolicy, ConflictResolution, CustomCodecParams, DecodeComplexity, DecodeComplexityError,
    DecodeComplexityOption, Effort, EffortError, EncodeParams, EncodeParamsError, Fidelity,
    FidelityTargetError, LossyTarget, OperatingPoint, ResolutionAdjustment, ResolutionAxis,
    custom_params_eq,
};

use crate::{key_frame::KeyFrameConfig, low_complexity_decode::LowComplexityDecode, rd::EncMode};

mod still;
pub use still::{StillConfig, StillJob};

const ALLINTRA_MAX_SPEED: i32 = 9;
const GOOD_MAX_SPEED: i32 = 3;

/// Low-overhead AV1 OBU format emitted by the native encoder.
pub const AV1_OBU: ImageFormat = ImageFormat::Custom(&AV1_OBU_DEFINITION);

static AV1_OBU_DEFINITION: ImageFormatDefinition = ImageFormatDefinition::new(
    "av1-obu",
    None,
    "AV1 OBU",
    "obu",
    &["obu"],
    "video/av1",
    &["video/av1"],
    false,
    false,
    true,
    true,
    3,
    |data| data.starts_with(&[0x12, 0x00, 0x0a]),
);

/// Optional native overrides for a zencodec [`EncodeParams`] request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AomParams {
    cpu_used: Option<i32>,
    sharpness: Option<i32>,
    fast_decode: Option<bool>,
}

impl AomParams {
    /// A patch with all fields unset.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pin the native speed. Larger values encode faster.
    pub fn with_cpu_used(mut self, speed: i32) -> Self {
        self.cpu_used = Some(speed);
        self
    }

    /// Set libaom sharpness (0–7).
    pub fn with_sharpness(mut self, sharpness: i32) -> Self {
        self.sharpness = Some(sharpness);
        self
    }

    /// Pin GOOD low-complexity decode tuning.
    pub fn with_fast_decode(mut self, enabled: bool) -> Self {
        self.fast_decode = Some(enabled);
        self
    }

    /// Native speed, when set.
    pub fn cpu_used(&self) -> Option<i32> {
        self.cpu_used
    }

    /// Native sharpness, when set.
    pub fn sharpness(&self) -> Option<i32> {
        self.sharpness
    }

    /// Native low-complexity decode flag, when set.
    pub fn fast_decode(&self) -> Option<bool> {
        self.fast_decode
    }
}

impl CustomCodecParams for AomParams {
    fn format(&self) -> ImageFormat {
        AV1_OBU
    }

    fn dyn_eq(&self, other: &dyn CustomCodecParams) -> bool {
        custom_params_eq(self, other)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum DecodeFilterOverride {
    Fast { restoration: bool },
    Fastest { restoration: bool, cdef: bool },
}

impl KeyFrameConfig {
    /// Apply zencodec parameters to an ALLINTRA planar configuration.
    pub fn try_with_params(self, params: &EncodeParams) -> Result<Self, EncodeParamsError> {
        self.try_resolve_operating_point(params)
            .map(|(config, _)| config)
    }

    /// Apply the request and report the effective native settings.
    ///
    /// Fast disables loop restoration. Fastest also disables CDEF.
    /// A request without a decode tier retains the previous profile. Normal
    /// (or Unconstrained) restores the filters suppressed by that profile.
    /// To change the baseline filter flags, select Normal before editing them.
    pub fn try_resolve_operating_point(
        self,
        params: &EncodeParams,
    ) -> Result<(Self, OperatingPoint), EncodeParamsError> {
        let mut frame = self;
        let inherited = match frame.decode_filter_override {
            Some(DecodeFilterOverride::Fast { restoration }) => {
                frame.enable_restoration |= restoration;
                DecodeComplexity::Fast
            }
            Some(DecodeFilterOverride::Fastest { restoration, cdef }) => {
                frame.enable_restoration |= restoration;
                frame.enable_cdef |= cdef;
                DecodeComplexity::Fastest
            }
            None => DecodeComplexity::Normal,
        };
        let point = resolve(&mut frame, None, inherited, params)?;
        let tier = point.effective_decode_complexity();
        frame.decode_filter_override = match tier {
            DecodeComplexity::Fast => Some(DecodeFilterOverride::Fast {
                restoration: frame.enable_restoration,
            }),
            DecodeComplexity::Fastest => Some(DecodeFilterOverride::Fastest {
                restoration: frame.enable_restoration,
                cdef: frame.enable_cdef,
            }),
            _ => None,
        };
        apply_still_filters(&mut frame, tier);
        frame
            .validate_configuration()
            .map_err(|error| EncodeParamsError::Codec(Box::new(whereat::at!(error))))?;
        Ok((frame, point))
    }
}

const STILL_DECODE_OPTIONS: &[DecodeComplexityOption] = &[
    DecodeComplexityOption::new(DecodeComplexity::Normal, "Configured AV1 filters")
        .with_alias(DecodeComplexity::Unconstrained)
        .with_native_level(0),
    DecodeComplexityOption::new(DecodeComplexity::Fast, "Disable loop restoration")
        .with_native_level(1),
    DecodeComplexityOption::new(DecodeComplexity::Fastest, "Disable restoration and CDEF")
        .with_native_level(2),
];

pub(super) fn apply_still_filters(frame: &mut KeyFrameConfig, tier: DecodeComplexity) {
    if matches!(tier, DecodeComplexity::Fast | DecodeComplexity::Fastest) {
        frame.enable_restoration = false;
    }
    if tier == DecodeComplexity::Fastest {
        frame.enable_cdef = false;
    }
}

pub(super) fn effective_fidelity(cq: i32) -> Fidelity {
    if cq == 0 {
        Fidelity::Lossless
    } else {
        Fidelity::codec_quality(cq as f32)
    }
}

pub(super) fn native_cq(fidelity: Fidelity, good: bool) -> Result<i32, FidelityTargetError> {
    match fidelity {
        Fidelity::Lossless if !good => Ok(0),
        Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q))
            if (1.0..=63.0).contains(&q) && q.fract() == 0.0 =>
        {
            Ok(q as i32)
        }
        Fidelity::Lossy(
            LossyTarget::CodecSpecificQuality(q)
            | LossyTarget::ApproxSsim2(q)
            | LossyTarget::ApproxButteraugli(q)
            | LossyTarget::ApproxZensimA(q)
            | LossyTarget::ApproxZensimB(q),
        ) if !q.is_finite() => Err(FidelityTargetError::NonFinite),
        _ => Err(FidelityTargetError::Unreported),
    }
}

fn select_speed(
    effort: Effort,
    max_speed: i32,
    policy: ConflictPolicy,
    adjustments: &mut Vec<ResolutionAdjustment>,
) -> Result<i32, EffortError> {
    effort.validate()?;
    let (speed, clamped) = match effort {
        Effort::CodecSpecific(speed) => {
            (speed.clamp(0, max_speed), !(0..=max_speed).contains(&speed))
        }
        Effort::Fixed(level) => {
            let native = level.min(1.0) * max_speed as f32;
            let rounded = native.round();
            if level <= 1.0 && native != rounded {
                adjustments.push(ResolutionAdjustment::Snapped {
                    axis: ResolutionAxis::Effort,
                    detail: "rounded to the nearest AV1 speed",
                });
            }
            (max_speed - rounded as i32, level > 1.0)
        }
        _ => return Err(EffortError::Unsupported),
    };
    if clamped {
        if policy != ConflictPolicy::SnapToSupported {
            return Err(EffortError::Unsupported);
        }
        adjustments.push(ResolutionAdjustment::Clamped {
            axis: ResolutionAxis::Effort,
            detail: "bounded to the supported AV1 speed range",
        });
    }
    Ok(speed)
}

pub(crate) fn resolve(
    frame: &mut KeyFrameConfig,
    video_fast_decode: Option<&mut bool>,
    inherited: DecodeComplexity,
    params: &EncodeParams,
) -> Result<OperatingPoint, EncodeParamsError> {
    let good = video_fast_decode.is_some();
    let max_speed = if good {
        GOOD_MAX_SPEED
    } else {
        ALLINTRA_MAX_SPEED
    };
    let policy = params.conflict_policy();
    let (custom, ignored) = policy.extract_custom::<AomParams>(params)?;
    let custom = custom.copied().unwrap_or_default();
    let mut adjustments: Vec<_> = ignored.into_iter().collect();

    if let Some(fidelity) = params.fidelity() {
        frame.cq_level = native_cq(fidelity, good)?;
    }
    if frame.cq_level == 0 && (frame.superres_denom != 0 || frame.film_grain.is_some()) {
        return Err(FidelityTargetError::Unreported.into());
    }
    if let Some(alpha) = params.alpha_quality() {
        let axis = ResolutionAxis::AlphaQuality;
        if !(0.0..=100.0).contains(&alpha) {
            return Err(EncodeParamsError::InvalidValue {
                axis,
                detail: "alpha quality must be finite and in 0..=100",
            });
        }
        let detail = "raw AV1 has no alpha channel";
        if policy == ConflictPolicy::Strict {
            return Err(EncodeParamsError::UnsupportedKnob { axis, detail });
        }
        adjustments.push(ResolutionAdjustment::IgnoredUnsupported { axis, detail });
    }
    if params.prefer_streaming().is_some() {
        adjustments.push(ResolutionAdjustment::IgnoredUnsupported {
            axis: ResolutionAxis::Streaming,
            detail: "the native encoder consumes complete frames",
        });
    }

    let effort = match (params.effort(), params.generic_effort()) {
        (Some(effort), Some(_)) => {
            let detail = "effort takes precedence over generic_effort";
            if policy == ConflictPolicy::Strict {
                return Err(zencodec::encode::CustomParamsError::Conflict {
                    axis: ResolutionAxis::Effort,
                    detail,
                }
                .into());
            }
            adjustments.push(ResolutionAdjustment::StandardOverridden {
                axis: ResolutionAxis::Effort,
                detail,
            });
            Some(effort)
        }
        (None, Some(generic)) => Some(Effort::CodecSpecific(max_speed.saturating_sub(generic))),
        (effort, None) => effort,
    };
    let standard_speed = effort
        .map(|effort| select_speed(effort, max_speed, policy, &mut adjustments))
        .transpose()?;
    frame.cpu_used = merge_pin(
        standard_speed,
        custom.cpu_used,
        frame.cpu_used,
        policy,
        ResolutionAxis::Effort,
        "cpu_used",
        &mut adjustments,
    )?;
    if !(0..=max_speed).contains(&frame.cpu_used) {
        return Err(EffortError::Unsupported.into());
    }
    if let Some(sharpness) = custom.sharpness {
        frame.quality.sharpness = sharpness;
    }
    let fast_available = good
        && LowComplexityDecode::for_encoder(
            true,
            EncMode::Good,
            frame.cpu_used,
            frame.width,
            frame.height,
            frame.quality.sharpness as u8,
        )
        .is_some();

    let requested_tier = params.decode_complexity();
    let (mut tier, standard_fast) = match requested_tier {
        Some(DecodeComplexity::Unconstrained | DecodeComplexity::Normal) => {
            (DecodeComplexity::Normal, good.then_some(false))
        }
        Some(DecodeComplexity::Fast) if good => {
            let snap = !fast_available && policy == ConflictPolicy::SnapToSupported;
            if snap {
                adjustments.push(ResolutionAdjustment::Snapped {
                    axis: ResolutionAxis::DecodeComplexity,
                    detail: "GOOD low-complexity tuning is unavailable for this configuration",
                });
            }
            (DecodeComplexity::Normal, Some(!snap))
        }
        Some(DecodeComplexity::Fast) => (DecodeComplexity::Fast, None),
        Some(DecodeComplexity::Fastest) => {
            (DecodeComplexity::Fastest, good.then_some(fast_available))
        }
        Some(_) => return Err(DecodeComplexityError::Unsupported.into()),
        None => (inherited, None),
    };
    let fast = merge_pin(
        standard_fast,
        custom.fast_decode,
        video_fast_decode.as_deref().copied().unwrap_or(false) && fast_available,
        policy,
        ResolutionAxis::DecodeComplexity,
        "fast_decode",
        &mut adjustments,
    )?;
    if fast && !fast_available {
        return Err(DecodeComplexityError::Unsupported.into());
    }
    if let Some(enabled) = video_fast_decode {
        *enabled = fast;
        if tier != DecodeComplexity::Fastest {
            tier = if fast {
                DecodeComplexity::Fast
            } else {
                DecodeComplexity::Normal
            };
        }
    }

    let level = match tier {
        DecodeComplexity::Fastest => 2,
        DecodeComplexity::Fast => 1,
        _ => 0,
    };
    let mut point = OperatingPoint::new(tier)
        .with_effective_fidelity(effective_fidelity(frame.cq_level))
        .with_effective_effort(Effort::CodecSpecific(frame.cpu_used))
        .with_effective_native_effort(frame.cpu_used)
        .with_effective_decode_level(level)
        .with_resolved_custom(
            AomParams::new()
                .with_cpu_used(frame.cpu_used)
                .with_sharpness(frame.quality.sharpness)
                .with_fast_decode(fast),
        )
        .with_adjustments(adjustments);
    if let Some(tier) = requested_tier {
        point = point.with_requested_decode_complexity(tier);
    }
    if let Some(effort) = effort {
        point = point.with_requested_effort(effort);
    }
    if let Some(fidelity) = params.fidelity() {
        point = point.with_requested_fidelity(fidelity);
    }
    Ok(point)
}

fn merge_pin<T: Copy + PartialEq>(
    standard: Option<T>,
    custom: Option<T>,
    default: T,
    policy: ConflictPolicy,
    axis: ResolutionAxis,
    field: &'static str,
    adjustments: &mut Vec<ResolutionAdjustment>,
) -> Result<T, EncodeParamsError> {
    if let (Some(standard), Some(custom)) = (standard, custom)
        && standard != custom
    {
        let (winner, adjustment) = policy.resolve_conflict(
            axis,
            field,
            "standard request differs from the native AV1 pin",
        )?;
        adjustments.push(adjustment);
        return Ok(if winner == ConflictResolution::UseCustom {
            custom
        } else {
            standard
        });
    }
    Ok(standard.or(custom).unwrap_or(default))
}
