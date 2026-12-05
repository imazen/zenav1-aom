//! Borrow decoded samples through zenpixels.

use whereat::{At, at};
use zenpixels::{
    AlphaMode, BitPacking, BufferError, ChromaSiting, Cicp, ColorSpace, PlanarView, PlaneFormat,
    PlaneRole, PlaneView, SampleType, SignalRange, Transfer,
};

use crate::frame::FrameDecode;

impl FrameDecode {
    /// The raw H.273 codes and range signaled by the AV1 sequence header.
    pub fn cicp(&self) -> Result<Cicp, At<BufferError>> {
        let code = |value| u8::try_from(value).map_err(|_| at!(BufferError::IncompatibleLayout));
        Ok(Cicp::new(
            code(self.color_primaries)?,
            code(self.transfer_characteristics)?,
            code(self.matrix_coefficients)?,
            self.full_range,
        ))
    }

    /// Borrow all visible samples without copying or converting them.
    ///
    /// Samples remain right-aligned u16 codes at the stream's exact bit depth.
    /// Identity-matrix color is exposed as G, B and R planes. Other color
    /// streams use Y, Cb and Cr. Unmapped H.273 codes remain available via
    /// [`Self::cicp`].
    pub fn planar_view(&self) -> Result<PlanarView<'_>, At<BufferError>> {
        let cicp = self.cicp()?;
        let dims = |w, h| {
            let convert = |n| u32::try_from(n).map_err(|_| at!(BufferError::InvalidDimensions));
            Ok::<_, At<BufferError>>((convert(w)?, convert(h)?))
        };
        let (width, height) = dims(self.width, self.height)?;
        let packing = match self.bit_depth {
            8 | 10 | 12 => BitPacking::lsb(self.bit_depth as u8).expect("nonzero code depth"),
            _ => return Err(at!(BufferError::IncompatibleLayout)),
        };
        let format = |role, hx, vy| {
            PlaneFormat::new(role, SampleType::U16)
                .with_subsampling(hx, vy)
                .try_with_packing(packing)
                .map_err(|_| at!(BufferError::IncompatibleLayout))
        };
        let identity = cicp.matrix_coefficients == 0 && !self.monochrome;
        let y = PlaneView::from_samples(
            &self.y,
            width,
            height,
            format(if identity { PlaneRole::G } else { PlaneRole::Y }, 1, 1)?,
        )?;
        let mut view = if self.monochrome {
            PlanarView::new(width, height, &[y])
        } else {
            let (cw, ch) = dims(self.width_uv, self.height_uv)?;
            let (hx, vy) = match (self.subsampling_x, self.subsampling_y) {
                (0, 0) => (1, 1),
                (1, 0) => (2, 1),
                (1, 1) => (2, 2),
                _ => return Err(at!(BufferError::IncompatibleLayout)),
            };
            let u = PlaneView::from_samples(
                &self.u,
                cw,
                ch,
                format(
                    if identity {
                        PlaneRole::B
                    } else {
                        PlaneRole::Cb
                    },
                    hx,
                    vy,
                )?,
            )?;
            let v = PlaneView::from_samples(
                &self.v,
                cw,
                ch,
                format(
                    if identity {
                        PlaneRole::R
                    } else {
                        PlaneRole::Cr
                    },
                    hx,
                    vy,
                )?,
            )?;
            PlanarView::new(width, height, &[y, u, v])
        }?;
        let range = if self.full_range {
            SignalRange::Full
        } else {
            SignalRange::Narrow
        };
        let siting = match self.chroma_sample_position {
            1 => ChromaSiting::Left,
            2 => ChromaSiting::TopLeft,
            _ => ChromaSiting::Unknown,
        };
        view = view
            .with_matrix_coefficients(cicp.matrix())
            .with_range_override(range)
            .with_chroma_siting(siting);
        if self.monochrome {
            if let Some(transfer) = Transfer::from_cicp(cicp.transfer_characteristics) {
                view = view.with_color(ColorSpace::Gray {
                    transfer,
                    range,
                    alpha: AlphaMode::None,
                    diffuse_white: None,
                });
            }
        } else {
            let rgb = Cicp::new(
                cicp.color_primaries,
                cicp.transfer_characteristics,
                0,
                self.full_range,
            );
            if let Ok(color) = rgb.to_color_space(AlphaMode::None) {
                view = view.with_color(color);
            }
        }
        Ok(view)
    }
}
