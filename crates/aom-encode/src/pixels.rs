//! Encode native AV1 samples from zenpixels views.

use core::mem::size_of;
use std::borrow::Cow;

use whereat::{At, at};
use zenpixels::{
    BitPacking, ChannelOrder, ChromaSiting, Cicp, CicpTag, ColorSpace, MatrixCoefficients,
    Orientation, PixelFormat, PixelView, PlanarView, PlaneRole, PlaneView, SampleEncoding,
    SampleType, SignalRange,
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
enum ChannelSource<'a> {
    Plane(PlaneView<'a>),
    Packed {
        view: &'a PixelView<'a>,
        encoding: SampleEncoding,
        components: usize,
    },
}

#[derive(Clone, Copy)]
struct Channel<'a> {
    source: ChannelSource<'a>,
    component: usize,
}

fn sample_encoding_for(sample: SampleType, packing: BitPacking) -> Option<SampleEncoding> {
    if !matches!(sample, SampleType::U8 | SampleType::U16) {
        return None;
    }
    let storage_bits = sample.bits();
    let (code_bits, bit_shift) = match packing {
        BitPacking::Full => (storage_bits, 0),
        BitPacking::Lsb { bits } => (bits.get(), 0),
        BitPacking::Msb { bits } => {
            let b = bits.get();
            if b > storage_bits {
                return None;
            }
            (b, storage_bits - b)
        }
        BitPacking::Shifted { bits, shift } => (bits.get(), shift.get()),
        _ => return None,
    };
    SampleEncoding::new(sample, code_bits, bit_shift).ok()
}

impl<'a> Channel<'a> {
    fn width(self) -> usize {
        match self.source {
            ChannelSource::Plane(plane) => plane.width() as usize,
            ChannelSource::Packed { view, .. } => view.width() as usize,
        }
    }

    fn height(self) -> usize {
        match self.source {
            ChannelSource::Plane(plane) => plane.height() as usize,
            ChannelSource::Packed { view, .. } => view.height() as usize,
        }
    }

    fn encoding(self) -> Result<SampleEncoding, KeyFrameError> {
        let enc = match self.source {
            ChannelSource::Plane(plane) => {
                let format = plane.format();
                if self.component >= usize::from(format.components()) {
                    return Err(KeyFrameError::Unsupported(
                        "zenpixels channel is not an integer code plane",
                    ));
                }
                sample_encoding_for(format.sample(), format.packing())
            }
            ChannelSource::Packed { encoding, .. } => Some(encoding),
        };
        enc.ok_or(KeyFrameError::Unsupported(
            "zenpixels channel is not an integer code plane",
        ))
    }

    fn depth(self) -> Result<u8, KeyFrameError> {
        av1_depth(self.encoding()?.code_bits())
    }

    fn borrow_u16(
        self,
        bits: u8,
        opts: &EncodeConfig<'_>,
    ) -> Result<Option<(&'a [u16], usize)>, KeyFrameError> {
        let (samples, stride, width, height) = match self.source {
            ChannelSource::Plane(plane) => {
                let format = plane.format();
                if format.components() != 1
                    || format.sample() != SampleType::U16
                    || !matches!(format.packing(), BitPacking::Lsb { .. })
                {
                    return Ok(None);
                }
                let Ok(Some((samples, stride))) = plane.as_strided_samples::<u16>() else {
                    return Ok(None);
                };
                (
                    samples,
                    stride,
                    plane.width() as usize,
                    plane.height() as usize,
                )
            }
            ChannelSource::Packed {
                view, components, ..
            } => {
                let layout = view.format().layout();
                if components != 1
                    || layout.sample() != SampleType::U16
                    || !matches!(layout.packing(), BitPacking::Lsb { .. })
                {
                    return Ok(None);
                }
                let Some((bytes, stride_bytes)) = view.as_strided() else {
                    return Ok(None);
                };
                if stride_bytes % size_of::<u16>() != 0 {
                    return Ok(None);
                }
                let Ok(samples) = bytemuck::try_cast_slice::<u8, u16>(bytes) else {
                    return Ok(None);
                };
                (
                    samples,
                    stride_bytes / size_of::<u16>(),
                    view.width() as usize,
                    view.height() as usize,
                )
            }
        };
        let limit = 1u16 << bits;
        for row in 0..height {
            opts.check_stop()?;
            if samples[row * stride..row * stride + width]
                .iter()
                .any(|&code| code >= limit)
            {
                // zenpixels permits nonzero unused bits in LSB packing.
                return Ok(None);
            }
        }
        Ok(Some((samples, stride)))
    }

    fn read_u16_plane(self, opts: &EncodeConfig<'_>) -> Result<Vec<u16>, KeyFrameError> {
        let width = self.width();
        let height = self.height();
        let mut samples = reserve_samples(width, height)?;
        samples.resize(width * height, 0);
        if let ChannelSource::Plane(plane) = self.source
            && let Ok(codes) = plane.as_code_plane(self.component)
        {
            for (y, row) in samples.chunks_exact_mut(width).enumerate() {
                opts.check_stop()?;
                codes
                    .read_codes(0, y, row)
                    .map_err(|_| KeyFrameError::InternalInvariant("validated zenpixels row"))?;
            }
            return Ok(samples);
        }
        let enc = self.encoding()?;
        let shift = enc.bit_shift();
        let mask = ((1u32 << enc.code_bits()) - 1) as u16;
        let (rows, components) = match self.source {
            ChannelSource::Plane(plane) => (plane.rows(), usize::from(plane.format().components())),
            ChannelSource::Packed {
                view, components, ..
            } => (view.rows(), components),
        };
        let comp = self.component;
        match enc.storage() {
            SampleType::U8 => {
                for (src_row, dst_row) in rows.zip(samples.chunks_exact_mut(width)) {
                    opts.check_stop()?;
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let raw = u16::from(src_row[x * components + comp]);
                        *dst = (raw >> shift) & mask;
                    }
                }
            }
            SampleType::U16 => {
                for (src_row, dst_row) in rows.zip(samples.chunks_exact_mut(width)) {
                    opts.check_stop()?;
                    for (x, dst) in dst_row.iter_mut().enumerate() {
                        let off = (x * components + comp) * size_of::<u16>();
                        let raw = u16::from_ne_bytes([src_row[off], src_row[off + 1]]);
                        *dst = (raw >> shift) & mask;
                    }
                }
            }
            _ => {
                return Err(KeyFrameError::Unsupported(
                    "zenpixels channel is not an integer code plane",
                ));
            }
        }
        Ok(samples)
    }
}

struct PackedFormat {
    encoding: SampleEncoding,
    monochrome: bool,
    components: usize,
    order: [Option<usize>; 3],
    color: ColorDescription,
}

impl PackedFormat {
    fn new(format: &PixelFormat, mut color: ColorDescription) -> Result<Self, KeyFrameError> {
        let layout = format.layout();
        let (monochrome, components, order) = match layout.order() {
            ChannelOrder::Gray => (true, 1usize, [Some(0), None, None]),
            ChannelOrder::Rgb => (false, 3usize, [Some(1), Some(2), Some(0)]),
            ChannelOrder::Bgr => (false, 3usize, [Some(1), Some(0), Some(2)]),
            _ => {
                return Err(KeyFrameError::Unsupported(
                    "zenpixels packed input must be gray, RGB or BGR",
                ));
            }
        };
        let encoding = sample_encoding_for(layout.sample(), layout.packing())
            .ok_or(KeyFrameError::Unsupported("zenpixels packed sample layout"))?;
        av1_depth(encoding.code_bits())?;
        let space = format.color();
        apply_color_space(space, &mut color, monochrome)?;
        if let Some(range) = space.range() {
            color.full_range = range == SignalRange::Full;
        }
        if !monochrome {
            color.matrix_coefficients = 0;
        }
        Ok(Self {
            encoding,
            monochrome,
            components,
            order,
            color,
        })
    }

    fn shifts(&self) -> (usize, usize) {
        if self.monochrome { (1, 1) } else { (0, 0) }
    }
}

fn av1_depth(bits: u8) -> Result<u8, KeyFrameError> {
    match bits {
        8 | 10 | 12 => Ok(bits),
        _ => Err(KeyFrameError::Unsupported(
            "zenpixels AV1 code depth must be 8, 10 or 12",
        )),
    }
}

#[cfg(feature = "zencodec")]
pub(crate) fn packed_config(
    mut frame: KeyFrameConfig,
    width: u32,
    height: u32,
    format: &PixelFormat,
) -> Result<KeyFrameConfig, KeyFrameError> {
    let packed = PackedFormat::new(format, frame.color)?;
    frame.width = width as usize;
    frame.height = height as usize;
    frame.bit_depth = packed.encoding.code_bits();
    frame.monochrome = packed.monochrome;
    (frame.ss_x, frame.ss_y) = packed.shifts();
    frame.color = packed.color;
    Ok(frame)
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
        view: &'a PixelView<'a>,
        fallback: ColorDescription,
    ) -> Result<Self, KeyFrameError> {
        check_side_data(view.orientation(), view.hdr_ref().is_some())?;
        let format = PackedFormat::new(view.format(), fallback)?;
        let source = ChannelSource::Packed {
            view,
            encoding: format.encoding,
            components: format.components,
        };
        Ok(Self {
            channels: format
                .order
                .map(|component| component.map(|component| Channel { source, component })),
            width: view.width() as usize,
            height: view.height() as usize,
            bits: format.encoding.code_bits(),
            monochrome: format.monochrome,
            shifts: format.shifts(),
            color: format.color,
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
            view.plane_by_role(role).map(|plane| Channel {
                source: ChannelSource::Plane(plane),
                component,
            })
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
        let plane_of = |ch: Channel<'a>| match ch.source {
            ChannelSource::Plane(plane) => plane,
            ChannelSource::Packed { .. } => unreachable!("PlanarView yields PlaneView"),
        };
        if plane_of(y).format().subsampling_divisors() != (1, 1) {
            return Err(KeyFrameError::Unsupported(
                "zenpixels luma or green plane must be full resolution",
            ));
        }
        let subsampling = u.map(|ch| plane_of(ch).format().subsampling_divisors());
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
            if Some(plane_of(channel).format().subsampling_divisors()) != subsampling
                || channel.encoding()?.code_bits() != bits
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
            strides[i] = channel.width();
            if let Some((samples, stride)) = channel.borrow_u16(self.bits, opts)? {
                strides[i] = stride;
                storage[i] = Cow::Borrowed(samples);
            } else {
                scratch += 2 * channel.width() as u64 * channel.height() as u64;
            }
        }
        opts.check_memory(native_memory.saturating_add(scratch))?;
        for (i, channel) in self.channels.iter().copied().enumerate() {
            let Some(channel) = channel else { continue };
            if !storage[i].is_empty() {
                continue;
            }
            storage[i] = Cow::Owned(channel.read_u16_plane(opts)?);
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
