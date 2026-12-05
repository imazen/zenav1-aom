//! Encode native AV1 samples from zenpixels views.

use core::mem::size_of;
use std::borrow::Cow;

use whereat::{At, at};
use zenpixels::{
    BitPacking, ChannelOrder, ChromaSiting, Cicp, CicpTag, CodePlane, ColorSpace,
    MatrixCoefficients, Orientation, PixelView, PlanarView, PlaneComponents, PlaneFormat,
    PlaneRole, PlaneView, SampleType, SignalRange,
};

use crate::key_frame::{
    ColorDescription, EncodeConfig, KeyFrameConfig, KeyFrameError, KeyFramePlanes,
    encode_key_frame_with, reserve_samples,
};

impl ColorDescription {
    /// Build the AV1 color description from raw H.273 codes and chroma siting.
    pub fn from_cicp(cicp: Cicp, siting: ChromaSiting) -> Result<Self, At<KeyFrameError>> {
        let color = Self {
            color_primaries: u32::from(cicp.color_primaries),
            transfer_characteristics: u32::from(cicp.transfer_characteristics),
            matrix_coefficients: u32::from(cicp.matrix_coefficients),
            full_range: cicp.full_range,
            chroma_sample_position: chroma_position(siting, 0).map_err(|err| at!(err))?,
        };
        Ok(color)
    }
}

impl KeyFrameConfig {
    /// Derive an ALLINTRA speed-0 configuration from a zenpixels planar frame.
    ///
    /// Accepts mono, YCbCr 4:4:4 / 4:2:2 / 4:2:0 and planar RGB at 8, 10 or
    /// 12 bits. YCbCr can have separate or interleaved chroma planes.
    /// When the view leaves a color field unspecified, the codec defaults apply.
    pub fn from_planar(pixels: &PlanarView<'_>, cq: i32) -> Result<Self, At<KeyFrameError>> {
        let input =
            PlanarInput::new(pixels, ColorDescription::default()).map_err(|err| at!(err))?;
        let config = input.still_config(cq);
        config.validate_configuration().map_err(|err| at!(err))?;
        Ok(config)
    }

    /// Derive an ALLINTRA speed-0 configuration from packed gray, RGB or BGR codes.
    /// RGB and BGR are encoded as AV1 identity-matrix G, B and R planes.
    pub fn from_pixels(pixels: &PixelView<'_>, cq: i32) -> Result<Self, At<KeyFrameError>> {
        let input = PlanarInput::from_packed(pixels, ColorDescription::default())
            .map_err(|err| at!(err))?;
        let config = input.still_config(cq);
        config.validate_configuration().map_err(|err| at!(err))?;
        Ok(config)
    }
}

/// Encode one ALLINTRA planar frame with the default limits and stop token.
pub fn encode_planar(
    pixels: &PlanarView<'_>,
    config: &KeyFrameConfig,
) -> Result<Vec<u8>, At<KeyFrameError>> {
    encode_planar_with(pixels, config, &EncodeConfig::new())
}

/// Encode one ALLINTRA frame from a zenpixels planar view.
///
/// The geometry, sample depth, subsampling and any declared color fields must
/// agree with the configuration. Right-aligned planar u16 samples with zero
/// padding bits are borrowed. Other supported layouts are unpacked into u16.
pub fn encode_planar_with(
    pixels: &PlanarView<'_>,
    config: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
) -> Result<Vec<u8>, At<KeyFrameError>> {
    config.validate_configuration().map_err(|err| at!(err))?;
    let (planes, opts) = prepare_planar(pixels, config, opts, config.estimate().peak_memory_bytes)?;
    encode_key_frame_with(planes.as_planes(), config, &opts).map_err(|err| at!(err))
}

/// Encode one ALLINTRA packed gray, RGB or BGR frame with the default limits and stop token.
pub fn encode_pixels(
    pixels: &PixelView<'_>,
    config: &KeyFrameConfig,
) -> Result<Vec<u8>, At<KeyFrameError>> {
    encode_pixels_with(pixels, config, &EncodeConfig::new())
}

/// Encode packed gray, RGB or BGR integer codes at 8, 10 or 12 bits.
///
/// The pixel format supplies the significant code depth and color description.
/// The samples are deinterleaved without a color transform.
pub fn encode_pixels_with(
    pixels: &PixelView<'_>,
    config: &KeyFrameConfig,
    opts: &EncodeConfig<'_>,
) -> Result<Vec<u8>, At<KeyFrameError>> {
    config.validate_configuration().map_err(|err| at!(err))?;
    config.check_limits(&opts.limits).map_err(|err| at!(err))?;
    opts.check_stop().map_err(|err| at!(err))?;
    let input = PlanarInput::from_packed(pixels, config.color).map_err(|err| at!(err))?;
    input.check_config(config).map_err(|err| at!(err))?;
    let (planes, opts) = input
        .prepare(opts, config.estimate().peak_memory_bytes)
        .map_err(|err| at!(err))?;
    encode_key_frame_with(planes.as_planes(), config, &opts).map_err(|err| at!(err))
}

pub(crate) fn prepare_planar<'a, 's>(
    pixels: &PlanarView<'a>,
    config: &KeyFrameConfig,
    opts: &EncodeConfig<'s>,
    native_memory: u64,
) -> Result<(PreparedPlanes<'a>, EncodeConfig<'s>), At<KeyFrameError>> {
    config.check_limits(&opts.limits).map_err(|err| at!(err))?;
    opts.check_stop().map_err(|err| at!(err))?;
    let input = PlanarInput::new(pixels, config.color).map_err(|err| at!(err))?;
    input.check_config(config).map_err(|err| at!(err))?;
    input.prepare(opts, native_memory).map_err(|err| at!(err))
}

#[derive(Clone, Copy)]
struct Channel<'a> {
    plane: PlaneView<'a>,
    component: usize,
}

impl<'a> Channel<'a> {
    fn depth(self) -> Result<u8, KeyFrameError> {
        let bits = self.codes()?.encoding().code_bits();
        if !matches!(bits, 8 | 10 | 12) {
            return Err(KeyFrameError::Unsupported(
                "zenpixels AV1 code depth must be 8, 10 or 12",
            ));
        }
        Ok(bits)
    }

    fn codes(self) -> Result<CodePlane<'a>, KeyFrameError> {
        self.plane.as_code_plane(self.component).map_err(|_| {
            KeyFrameError::Unsupported("zenpixels channel is not an integer code plane")
        })
    }

    fn borrow_u16(
        self,
        bits: u8,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<&'a [u16]>, KeyFrameError> {
        let format = self.plane.format();
        if format.components() != 1
            || format.sample() != SampleType::U16
            || !matches!(format.packing(), BitPacking::Lsb { .. })
        {
            return Ok(None);
        }
        let Ok(samples) = bytemuck::try_cast_slice::<u8, u16>(self.plane.data()) else {
            return Ok(None);
        };
        let stride = self.plane.stride_bytes() / size_of::<u16>();
        let width = self.plane.width() as usize;
        let limit = 1u16 << bits;
        for row in 0..self.plane.height() as usize {
            opts.check_stop()?;
            if samples[row * stride..row * stride + width]
                .iter()
                .any(|&code| code >= limit)
            {
                // zenpixels permits nonzero unused bits in LSB packing.
                return Ok(None);
            }
        }
        Ok(Some(samples))
    }
}

pub(crate) struct PlanarInput<'a> {
    channels: [Option<Channel<'a>>; 3],
    width: usize,
    height: usize,
    bits: u8,
    monochrome: bool,
    shifts: (usize, usize),
    color: ColorDescription,
}

impl<'a> PlanarInput<'a> {
    fn from_packed(
        view: &PixelView<'a>,
        fallback: ColorDescription,
    ) -> Result<Self, KeyFrameError> {
        check_side_data(view.orientation(), view.hdr_ref().is_some())?;
        let layout = view.format().layout();
        let (role, components) = match layout.order() {
            ChannelOrder::Gray => (PlaneRole::Y, [Some(0), None, None]),
            ChannelOrder::Rgb => (
                PlaneRole::Packed(PlaneComponents::Three),
                [Some(1), Some(2), Some(0)],
            ),
            ChannelOrder::Bgr => (
                PlaneRole::Packed(PlaneComponents::Three),
                [Some(1), Some(0), Some(2)],
            ),
            _ => {
                return Err(KeyFrameError::Unsupported(
                    "zenpixels packed input must be gray, RGB or BGR",
                ));
            }
        };
        let format = PlaneFormat::new(role, layout.sample())
            .try_with_packing(layout.packing())
            .map_err(|_| KeyFrameError::Unsupported("zenpixels packed sample layout"))?;
        let plane = PlaneView::new(
            view.as_strided_bytes(),
            view.width(),
            view.height(),
            view.stride_bytes(),
            format,
        )
        .map_err(|_| KeyFrameError::Unsupported("zenpixels packed plane geometry"))?;
        let monochrome = role == PlaneRole::Y;
        let mut color = fallback;
        let space = view.format().color();
        apply_color_space(space, &mut color, monochrome)?;
        if let Some(range) = space.range() {
            color.full_range = range == SignalRange::Full;
        }
        if !monochrome {
            color.matrix_coefficients = 0;
        }
        let bits = Channel {
            plane,
            component: 0,
        }
        .depth()?;
        Ok(Self {
            channels: components
                .map(|component| component.map(|component| Channel { plane, component })),
            width: view.width() as usize,
            height: view.height() as usize,
            bits,
            monochrome,
            shifts: if monochrome { (1, 1) } else { (0, 0) },
            color,
        })
    }

    pub(crate) fn new(
        view: &PlanarView<'a>,
        fallback: ColorDescription,
    ) -> Result<Self, KeyFrameError> {
        let unsupported = KeyFrameError::Unsupported(
            "zenpixels plane roles must be Y, Y/Cb/Cr, Y/interleaved chroma or R/G/B",
        );
        let get = |role, component| {
            view.plane_by_role(role)
                .map(|plane| Channel { plane, component })
        };
        let count = view.planes().len();
        let (y, u, v, rgb) = match get(PlaneRole::Y, 0) {
            Some(y) if count == 1 => (y, None, None, false),
            Some(y) if count == 2 => {
                if let Some(cb) = get(PlaneRole::CbCr, 0) {
                    (y, Some(cb), get(PlaneRole::CbCr, 1), false)
                } else if let Some(cb) = get(PlaneRole::CrCb, 1) {
                    (y, Some(cb), get(PlaneRole::CrCb, 0), false)
                } else {
                    return Err(unsupported);
                }
            }
            Some(y) if count == 3 => (
                y,
                Some(get(PlaneRole::Cb, 0).ok_or_else(|| unsupported.clone())?),
                Some(get(PlaneRole::Cr, 0).ok_or(unsupported)?),
                false,
            ),
            None if count == 3 => (
                get(PlaneRole::G, 0).ok_or_else(|| unsupported.clone())?,
                Some(get(PlaneRole::B, 0).ok_or_else(|| unsupported.clone())?),
                Some(get(PlaneRole::R, 0).ok_or(unsupported)?),
                true,
            ),
            _ => return Err(unsupported),
        };
        let bits = y.depth()?;
        let channels = [Some(y), u, v];
        if y.plane.format().subsampling_divisors() != (1, 1) {
            return Err(KeyFrameError::Unsupported(
                "zenpixels luma or green plane must be full resolution",
            ));
        }
        let subsampling = u.map(|plane| plane.plane.format().subsampling_divisors());
        let shifts = match subsampling {
            None | Some((2, 2)) if !rgb => (1, 1),
            Some((2, 1)) if !rgb => (1, 0),
            Some((1, 1)) => (0, 0),
            _ => {
                return Err(KeyFrameError::Unsupported(
                    "zenpixels chroma subsampling must be 4:4:4, 4:2:2 or 4:2:0; RGB must be full resolution",
                ));
            }
        };
        for channel in channels[1..].iter().copied().flatten() {
            if Some(channel.plane.format().subsampling_divisors()) != subsampling
                || channel.codes()?.encoding().code_bits() != bits
            {
                return Err(KeyFrameError::Unsupported(
                    "zenpixels channels must have matching chroma geometry and code depth",
                ));
            }
        }
        let (x, y) = view.crop_origin();
        if subsampling.is_some()
            && (!x.is_multiple_of(1 << shifts.0) || !y.is_multiple_of(1 << shifts.1))
        {
            return Err(KeyFrameError::Unsupported(
                "zenpixels crop starts between chroma samples",
            ));
        }
        let color = resolve_color(view, fallback, rgb, u.is_none())?;
        Ok(Self {
            channels,
            width: view.width() as usize,
            height: view.height() as usize,
            bits,
            monochrome: u.is_none(),
            shifts,
            color,
        })
    }

    pub(crate) fn still_config(&self, cq: i32) -> KeyFrameConfig {
        let mut config = KeyFrameConfig::allintra_speed0(
            self.width,
            self.height,
            self.bits,
            self.monochrome,
            self.shifts.0,
            self.shifts.1,
            cq,
        );
        config.color = self.color;
        config
    }

    fn check_config(&self, config: &KeyFrameConfig) -> Result<(), KeyFrameError> {
        if (
            self.width,
            self.height,
            self.bits,
            self.monochrome,
            self.shifts,
        ) != (
            config.width,
            config.height,
            config.bit_depth,
            config.monochrome,
            (config.ss_x, config.ss_y),
        ) {
            return Err(KeyFrameError::Unsupported(
                "zenpixels layout differs from the encoder configuration",
            ));
        }
        if self.color != config.color {
            return Err(KeyFrameError::Unsupported(
                "zenpixels color description differs from the encoder configuration",
            ));
        }
        Ok(())
    }

    fn prepare<'s>(
        &self,
        opts: &EncodeConfig<'s>,
        native_memory: u64,
    ) -> Result<(PreparedPlanes<'a>, EncodeConfig<'s>), KeyFrameError> {
        let mut storage = [
            Cow::Borrowed(&[][..]),
            Cow::Borrowed(&[][..]),
            Cow::Borrowed(&[][..]),
        ];
        let mut strides = [0; 3];
        let mut scratch = 0u64;
        for (i, channel) in self.channels.iter().copied().enumerate() {
            let Some(channel) = channel else { continue };
            strides[i] = channel.plane.width() as usize;
            if let Some(samples) = channel.borrow_u16(self.bits, opts)? {
                strides[i] = channel.plane.stride_bytes() / size_of::<u16>();
                storage[i] = Cow::Borrowed(samples);
            } else {
                scratch += 2 * u64::from(channel.plane.width()) * u64::from(channel.plane.height());
            }
        }
        opts.check_memory(native_memory.saturating_add(scratch))?;
        for (i, channel) in self.channels.iter().copied().enumerate() {
            let Some(channel) = channel else { continue };
            if !storage[i].is_empty() {
                continue;
            }
            let codes = channel.codes()?;
            let width = codes.width();
            let height = codes.height();
            let mut samples = reserve_samples(width, height)?;
            samples.resize(width * height, 0);
            for (y, row) in samples.chunks_exact_mut(width).enumerate() {
                opts.check_stop()?;
                codes
                    .read_codes(0, y, row)
                    .map_err(|_| KeyFrameError::InternalInvariant("validated zenpixels row"))?;
            }
            storage[i] = Cow::Owned(samples);
        }
        let mut limits = opts.limits;
        limits.max_memory_bytes = limits.max_memory_bytes.map(|max| max - scratch);
        Ok((
            PreparedPlanes { storage, strides },
            opts.with_limits(limits),
        ))
    }
}

pub(crate) struct PreparedPlanes<'a> {
    storage: [Cow<'a, [u16]>; 3],
    strides: [usize; 3],
}

impl PreparedPlanes<'_> {
    pub(crate) fn as_planes(&self) -> KeyFramePlanes<'_> {
        let [y, u, v] = &self.storage;
        KeyFramePlanes::new(y, u, v).with_strides(self.strides)
    }
}

fn resolve_color(
    view: &PlanarView<'_>,
    mut color: ColorDescription,
    rgb: bool,
    monochrome: bool,
) -> Result<ColorDescription, KeyFrameError> {
    check_side_data(view.orientation(), view.hdr_ref().is_some())?;
    if let Some(space) = view.color() {
        apply_color_space(space, &mut color, monochrome)?;
    }
    if let Some(range) = view.effective_range() {
        color.full_range = range == SignalRange::Full;
    }
    if let Some(matrix) = view.matrix_coefficients() {
        if rgb != (matrix == MatrixCoefficients::IDENTITY) {
            return Err(KeyFrameError::Unsupported(
                "zenpixels plane roles disagree with the declared matrix",
            ));
        }
        color.matrix_coefficients = u32::from(matrix.code());
    } else if rgb {
        color.matrix_coefficients = 0;
    }
    color.chroma_sample_position =
        chroma_position(view.chroma_siting(), color.chroma_sample_position)?;
    Ok(color)
}

fn check_side_data(orientation: Orientation, has_hdr: bool) -> Result<(), KeyFrameError> {
    if orientation != Orientation::Identity || has_hdr {
        return Err(KeyFrameError::Unsupported(
            "zenpixels orientation and HDR side data require a container or prior conversion",
        ));
    }
    Ok(())
}

fn apply_color_space(
    space: &ColorSpace,
    color: &mut ColorDescription,
    monochrome: bool,
) -> Result<(), KeyFrameError> {
    if let ColorSpace::Gray {
        transfer,
        diffuse_white: None,
        ..
    } = space
        && monochrome
        && !matches!(
            transfer,
            zenpixels::Transfer::Hlg(zenpixels::HlgMode::Display(_))
        )
    {
        color.transfer_characteristics = u32::from(transfer.to_cicp().ok_or(
            KeyFrameError::Unsupported("zenpixels gray transfer has no H.273 code"),
        )?);
        return Ok(());
    }
    let tag = CicpTag::from_color_space(space).map_err(|_| {
        KeyFrameError::Unsupported("zenpixels color has no lossless AV1 CICP representation")
    })?;
    if tag.custom_primaries().is_some() {
        return Err(KeyFrameError::Unsupported(
            "AV1 cannot signal custom primaries",
        ));
    }
    color.color_primaries = u32::from(tag.cicp().color_primaries);
    color.transfer_characteristics = u32::from(tag.cicp().transfer_characteristics);
    Ok(())
}

fn chroma_position(siting: ChromaSiting, fallback: u8) -> Result<u8, KeyFrameError> {
    match siting {
        ChromaSiting::Unknown => Ok(fallback),
        ChromaSiting::Left => Ok(1),
        ChromaSiting::TopLeft => Ok(2),
        _ => Err(KeyFrameError::Unsupported(
            "zenpixels chroma siting has no AV1 representation",
        )),
    }
}
