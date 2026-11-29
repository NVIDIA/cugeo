// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed preparation, selection and destination contracts for direct JPEG2000 reads.
//! Codec-enabled preparation options may retain an explicit shared Pool.

use crate::band_selection::BandSelection;
use crate::io::Window;
use crate::memory::{required_extent_bytes, Layout};
use crate::{DataType, Error, Result};
use std::sync::Arc;

/// Version of the backend-neutral prepared JPEG2000 contract.
pub const JPEG2000_PREPARED_CONTRACT_VERSION: u32 = 1;

pub(crate) fn auto_discard_level(spans: [f64; 2], output: [usize; 2], levels: u32) -> Result<u32> {
    if levels == 0
        || output.contains(&0)
        || spans.iter().any(|span| !span.is_finite() || *span <= 0.0)
    {
        return Err(Error::InvalidArgument(
            "resolution selection requires positive finite spans, output and levels".into(),
        ));
    }
    let mut selected = 0;
    for level in 1..levels {
        let factor = 2f64.powi(i32::try_from(level).unwrap_or(i32::MAX));
        if factor * 5.0 * (output[0] as f64) < 6.0 * spans[0]
            && factor * 5.0 * (output[1] as f64) < 6.0 * spans[1]
        {
            selected = level;
        } else {
            break;
        }
    }
    Ok(selected)
}

/// Explicit codec selection for a prepared owner.
///
/// An unavailable or rejected backend fails without retrying another backend.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Jpeg2000BackendPolicy {
    NvImageCodec = 1,
    DirectNvJpeg2000 = 2,
}

impl Jpeg2000BackendPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NvImageCodec => "nvimagecodec",
            Self::DirectNvJpeg2000 => "direct-nvjpeg2000",
        }
    }
}

/// First deterministic reason an explicit JPEG2000 route is ineligible.
///
/// Values describe planning and preparation rejection, before destination
/// mutation.  Runtime processing failures remain execution state and do not
/// get rewritten as eligibility failures.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Jpeg2000RejectionReason {
    None = 0,
    BackendUnavailable = 1,
    ResolutionUnsupported = 10,
    WindowOutOfBounds = 11,
    DestinationMismatch = 12,
    LayoutUnsupported = 13,
    CompressedFileTooLarge = 14,
    ScratchBoundUnavailable = 15,
    BackendRejected = 16,
}

impl Jpeg2000RejectionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::BackendUnavailable => "backend-unavailable",
            Self::ResolutionUnsupported => "resolution-unsupported",
            Self::WindowOutOfBounds => "window-out-of-bounds",
            Self::DestinationMismatch => "destination-mismatch",
            Self::LayoutUnsupported => "layout-unsupported",
            Self::CompressedFileTooLarge => "compressed-file-too-large",
            Self::ScratchBoundUnavailable => "scratch-bound-unavailable",
            Self::BackendRejected => "backend-rejected",
        }
    }
}

/// Whether a foreign scratch allocation is explicitly bounded.
///
/// `Unknown` means the capacity is not known, not that it is zero bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Jpeg2000ScratchLimit {
    Unknown,
    Explicit { capacity_bytes: usize },
}

impl Jpeg2000ScratchLimit {
    pub fn explicit(capacity_bytes: usize) -> Result<Self> {
        if capacity_bytes == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 explicit scratch capacity must be nonzero".into(),
            ));
        }
        Ok(Self::Explicit { capacity_bytes })
    }

    pub const fn is_known(self) -> bool {
        matches!(self, Self::Explicit { .. })
    }

    pub const fn capacity_bytes(self) -> Option<usize> {
        match self {
            Self::Unknown => None,
            Self::Explicit { capacity_bytes } => Some(capacity_bytes),
        }
    }
}

/// Preparation context, convenience stream, scratch policy and optional shared Pool.
///
/// The owner retains exactly one immutable compressed-file snapshot and
/// rejects it before allocation when it exceeds `max_compressed_bytes`.
/// Backend device and pinned-host scratch are separately known or unknown.
/// Caller-owned output capacity is not part of these retained limits.
#[derive(Clone, Debug)]
pub struct Jpeg2000PrepareOptions {
    context: usize,
    stream: usize,
    backend: Jpeg2000BackendPolicy,
    max_compressed_bytes: usize,
    device_scratch: Jpeg2000ScratchLimit,
    pinned_scratch: Jpeg2000ScratchLimit,
    indexes: Option<Arc<[u32]>>,
    #[cfg(feature = "nvjpeg2k")]
    pool: Option<crate::jpeg2000_pool::Pool>,
}

pub(crate) fn require_unselected_sampling_decoder(selection_supplied: bool) -> Result<()> {
    if selection_supplied {
        return Err(Error::InvalidArgument(
            "JPEG2000 sampling requires an unselected decoder".into(),
        ));
    }
    Ok(())
}

impl Jpeg2000PrepareOptions {
    pub fn new(
        context: usize,
        stream: usize,
        backend: Jpeg2000BackendPolicy,
        max_compressed_bytes: usize,
        device_scratch: Jpeg2000ScratchLimit,
        pinned_scratch: Jpeg2000ScratchLimit,
    ) -> Result<Self> {
        if context == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 preparation context is null".into(),
            ));
        }

        if max_compressed_bytes == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 maximum compressed-byte capacity must be nonzero".into(),
            ));
        }
        if matches!(
            device_scratch,
            Jpeg2000ScratchLimit::Explicit { capacity_bytes: 0 }
        ) || matches!(
            pinned_scratch,
            Jpeg2000ScratchLimit::Explicit { capacity_bytes: 0 }
        ) {
            return Err(Error::InvalidArgument(
                "JPEG2000 explicit scratch capacity must be nonzero".into(),
            ));
        }
        Ok(Self {
            context,
            stream,
            backend,
            max_compressed_bytes,
            device_scratch,
            pinned_scratch,
            indexes: None,
            #[cfg(feature = "nvjpeg2k")]
            pool: None,
        })
    }

    /// Retains the one-based output band sequence, including duplicates.
    /// The source checks the indexes against its component count at preparation.
    pub fn with_band_indexes(mut self, indexes: &[u32]) -> Result<Self> {
        if indexes.is_empty() {
            return Err(Error::InvalidArgument(
                "JPEG2000 band indexes are empty".into(),
            ));
        }
        self.indexes = Some(Arc::from(indexes));
        Ok(self)
    }

    pub(crate) fn band_indexes(&self) -> Option<&[u32]> {
        self.indexes.as_deref()
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn inherit_scratch(
        mut self,
        device: Jpeg2000ScratchLimit,
        pinned: Jpeg2000ScratchLimit,
    ) -> Self {
        self.device_scratch = device;
        self.pinned_scratch = pinned;
        self.pool = None;
        self
    }

    #[cfg(feature = "nvjpeg2k")]
    pub fn with_pool(mut self, pool: crate::jpeg2000_pool::Pool) -> Self {
        self.pool = Some(pool);
        self
    }

    #[cfg(feature = "nvjpeg2k")]
    pub fn pool(&self) -> Option<&crate::jpeg2000_pool::Pool> {
        self.pool.as_ref()
    }

    pub const fn context(&self) -> usize {
        self.context
    }

    pub const fn stream(&self) -> usize {
        self.stream
    }

    pub const fn backend(&self) -> Jpeg2000BackendPolicy {
        self.backend
    }

    pub const fn max_compressed_bytes(&self) -> usize {
        self.max_compressed_bytes
    }

    pub const fn device_scratch(&self) -> Jpeg2000ScratchLimit {
        self.device_scratch
    }

    pub const fn pinned_scratch(&self) -> Jpeg2000ScratchLimit {
        self.pinned_scratch
    }
}

/// Accepted, normalized image facts independent of the eventual codec.
///
/// Constructing this record means the native parser has already established
/// unsigned, equally sized, equally precise components and a uniform number
/// of resolution levels across the codestream.  Unsupported source forms use
/// a typed [`Jpeg2000RejectionReason`] instead of this record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jpeg2000ImageSpec {
    reference_grid: Jpeg2000ReferenceGrid,
    components: usize,
    precision: u8,
    dtype: DataType,
    resolution_levels: u32,
}

impl Jpeg2000ImageSpec {
    pub fn new(
        reference_grid: Jpeg2000ReferenceGrid,
        components: usize,
        precision: u8,
        resolution_levels: u32,
    ) -> Result<Self> {
        crate::jpeg2000::validate_component_contract(components, precision)?;
        let dtype = match precision {
            1..=8 => DataType::U8,
            9..=16 => DataType::U16,
            _ => {
                return Err(Error::Unsupported(
                    "JPEG2000 prepared v1 supports precision 1 through 16".into(),
                ))
            }
        };
        if resolution_levels == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 resolution-level count must be nonzero".into(),
            ));
        }
        Ok(Self {
            reference_grid,
            components,
            precision,
            dtype,
            resolution_levels,
        })
    }

    pub const fn width(self) -> usize {
        self.reference_grid.width()
    }

    pub const fn height(self) -> usize {
        self.reference_grid.height()
    }

    pub const fn reference_grid(self) -> Jpeg2000ReferenceGrid {
        self.reference_grid
    }

    pub const fn components(self) -> usize {
        self.components
    }

    pub const fn precision(self) -> u8 {
        self.precision
    }

    pub const fn dtype(self) -> DataType {
        self.dtype
    }

    pub const fn resolution_levels(self) -> u32 {
        self.resolution_levels
    }

    pub fn resolution_bounds(self, discard_levels: u32) -> Result<Jpeg2000ResolutionBounds> {
        if discard_levels >= self.resolution_levels {
            return Err(Error::Unsupported(format!(
                "JPEG2000 discard level {discard_levels} is outside {} resolution levels",
                self.resolution_levels
            )));
        }
        let x_origin = reduce_reference_coordinate(self.reference_grid.x_origin, discard_levels);
        let y_origin = reduce_reference_coordinate(self.reference_grid.y_origin, discard_levels);
        let x_limit = reduce_reference_coordinate(self.reference_grid.x_limit, discard_levels);
        let y_limit = reduce_reference_coordinate(self.reference_grid.y_limit, discard_levels);
        Jpeg2000ResolutionBounds::new(x_origin, y_origin, x_limit, y_limit)
    }

    pub fn resolution_dimensions(self, discard_levels: u32) -> Result<(usize, usize)> {
        let bounds = self.resolution_bounds(discard_levels)?;
        Ok((bounds.width(), bounds.height()))
    }
}

/// JPEG2000 reference-grid bounds from the SIZ marker.
///
/// `x_limit`/`y_limit` are the exclusive `Xsiz`/`Ysiz` coordinates and
/// `x_origin`/`y_origin` are `XOsiz`/`YOsiz`; they are not interchangeable
/// with width and height when the image origin is nonzero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jpeg2000ReferenceGrid {
    x_origin: usize,
    y_origin: usize,
    x_limit: usize,
    y_limit: usize,
}

impl Jpeg2000ReferenceGrid {
    pub fn new(x_origin: usize, y_origin: usize, x_limit: usize, y_limit: usize) -> Result<Self> {
        if x_origin >= x_limit || y_origin >= y_limit {
            return Err(Error::InvalidArgument(
                "JPEG2000 reference-grid limits must be greater than their origins".into(),
            ));
        }
        Ok(Self {
            x_origin,
            y_origin,
            x_limit,
            y_limit,
        })
    }

    pub const fn x_origin(self) -> usize {
        self.x_origin
    }

    pub const fn y_origin(self) -> usize {
        self.y_origin
    }

    pub const fn x_limit(self) -> usize {
        self.x_limit
    }

    pub const fn y_limit(self) -> usize {
        self.y_limit
    }

    pub const fn width(self) -> usize {
        self.x_limit - self.x_origin
    }

    pub const fn height(self) -> usize {
        self.y_limit - self.y_origin
    }
}

/// Exclusive reference-grid bounds at one selected resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jpeg2000ResolutionBounds {
    x_origin: usize,
    y_origin: usize,
    x_limit: usize,
    y_limit: usize,
}

impl Jpeg2000ResolutionBounds {
    fn new(x_origin: usize, y_origin: usize, x_limit: usize, y_limit: usize) -> Result<Self> {
        if x_origin >= x_limit || y_origin >= y_limit {
            return Err(Error::Unsupported(
                "JPEG2000 discard level collapses the reference-grid image extent".into(),
            ));
        }
        Ok(Self {
            x_origin,
            y_origin,
            x_limit,
            y_limit,
        })
    }

    pub const fn x_origin(self) -> usize {
        self.x_origin
    }

    pub const fn y_origin(self) -> usize {
        self.y_origin
    }

    pub const fn x_limit(self) -> usize {
        self.x_limit
    }

    pub const fn y_limit(self) -> usize {
        self.y_limit
    }

    pub const fn width(self) -> usize {
        self.x_limit - self.x_origin
    }

    pub const fn height(self) -> usize {
        self.y_limit - self.y_origin
    }
}

fn reduce_reference_coordinate(value: usize, discard_levels: u32) -> usize {
    if discard_levels >= usize::BITS {
        return usize::from(value != 0);
    }
    let divisor = 1usize << discard_levels;
    value / divisor + usize::from(value % divisor != 0)
}

/// Half-open source selection in coordinates of the selected resolution.
///
/// `discard_levels == 0` is full resolution.  Reduced reference-grid origins
/// and limits are independently ceil-divided by `2^discard_levels`; dimensions
/// are the resulting limit minus origin.  The window is local to that reduced
/// grid, not in full-resolution reference-grid coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jpeg2000Selection {
    discard_levels: u32,
    resolution_bounds: Jpeg2000ResolutionBounds,
    window: Window,
}

impl Jpeg2000Selection {
    pub fn new(
        image: Jpeg2000ImageSpec,
        discard_levels: u32,
        window: Option<Window>,
    ) -> Result<Self> {
        let resolution_bounds = image.resolution_bounds(discard_levels)?;
        let resolution_width = resolution_bounds.width();
        let resolution_height = resolution_bounds.height();
        let window = window.unwrap_or(Window::new(0, 0, resolution_width, resolution_height)?);
        if window.x() > resolution_width
            || window.y() > resolution_height
            || window.width() > resolution_width - window.x()
            || window.height() > resolution_height - window.y()
        {
            return Err(Error::InvalidArgument(
                "JPEG2000 window is outside the selected resolution".into(),
            ));
        }
        Ok(Self {
            discard_levels,
            resolution_bounds,
            window,
        })
    }

    pub const fn discard_levels(self) -> u32 {
        self.discard_levels
    }

    pub const fn resolution_width(self) -> usize {
        self.resolution_bounds.width()
    }

    pub const fn resolution_height(self) -> usize {
        self.resolution_bounds.height()
    }

    pub const fn resolution_bounds(self) -> Jpeg2000ResolutionBounds {
        self.resolution_bounds
    }

    pub const fn window(self) -> Window {
        self.window
    }
}

/// Pointer-free caller-owned CUDA destination contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jpeg2000DestinationSpec {
    width: usize,
    height: usize,
    components: usize,
    dtype: DataType,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    component_stride_bytes: usize,
    minimum_extent_bytes: usize,
    declared_extent_bytes: usize,
    layout: Layout,
}

impl Jpeg2000DestinationSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: usize,
        height: usize,
        components: usize,
        dtype: DataType,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        component_stride_bytes: usize,
        declared_extent_bytes: usize,
    ) -> Result<Self> {
        if !matches!(dtype, DataType::U8 | DataType::U16) {
            return Err(Error::Unsupported(
                "JPEG2000 prepared v1 output dtype must be UInt8 or UInt16".into(),
            ));
        }
        crate::jpeg2000::validate_component_contract(components, dtype.size() as u8 * 8)?;
        let layout = Layout::classify(
            width,
            height,
            components,
            row_stride_bytes,
            pixel_stride_bytes,
            component_stride_bytes,
            dtype,
        )?;
        let minimum_extent_bytes = required_extent_bytes(
            width,
            height,
            components,
            row_stride_bytes,
            pixel_stride_bytes,
            component_stride_bytes,
            dtype,
        )?;
        if declared_extent_bytes < minimum_extent_bytes {
            return Err(Error::Buffer(format!(
                "JPEG2000 destination requires {minimum_extent_bytes} bytes but declares {declared_extent_bytes}"
            )));
        }
        if !matches!(
            layout,
            Layout::TightlyPackedBip
                | Layout::PitchedBip
                | Layout::TightlyPackedBsq
                | Layout::PitchedBsq
                | Layout::SingleBandPacked
        ) {
            return Err(Error::Unsupported(
                "JPEG2000 destination must use packed or pitched BIP or BSQ".into(),
            ));
        }
        Ok(Self {
            width,
            height,
            components,
            dtype,
            row_stride_bytes,
            pixel_stride_bytes,
            component_stride_bytes,
            minimum_extent_bytes,
            declared_extent_bytes,
            layout,
        })
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub const fn components(self) -> usize {
        self.components
    }

    pub const fn dtype(self) -> DataType {
        self.dtype
    }

    pub const fn row_stride_bytes(self) -> usize {
        self.row_stride_bytes
    }

    pub const fn pixel_stride_bytes(self) -> usize {
        self.pixel_stride_bytes
    }

    pub const fn component_stride_bytes(self) -> usize {
        self.component_stride_bytes
    }

    pub const fn minimum_extent_bytes(self) -> usize {
        self.minimum_extent_bytes
    }

    pub const fn declared_extent_bytes(self) -> usize {
        self.declared_extent_bytes
    }

    pub const fn layout(self) -> Layout {
        self.layout
    }
}

/// Validated preparation controls, selection and destination specification.
#[derive(Clone, Debug)]
pub struct Jpeg2000PreparedReadSpec {
    image: Jpeg2000ImageSpec,
    options: Jpeg2000PrepareOptions,
    compressed_file_bytes: usize,
    selection: Jpeg2000Selection,
    destination: Jpeg2000DestinationSpec,
}

impl Jpeg2000PreparedReadSpec {
    pub fn new(
        image: Jpeg2000ImageSpec,
        options: Jpeg2000PrepareOptions,
        compressed_file_bytes: usize,
        selection: Jpeg2000Selection,
        destination: Jpeg2000DestinationSpec,
    ) -> Result<Self> {
        if compressed_file_bytes == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 compressed source must be nonempty".into(),
            ));
        }
        if compressed_file_bytes > options.max_compressed_bytes {
            return Err(Error::Buffer(format!(
                "JPEG2000 compressed source has {compressed_file_bytes} bytes but preparation permits {}",
                options.max_compressed_bytes
            )));
        }
        let resolution_bounds = image.resolution_bounds(selection.discard_levels)?;
        if selection.resolution_bounds != resolution_bounds {
            return Err(Error::InvalidArgument(
                "JPEG2000 selection was planned for a different source image".into(),
            ));
        }
        Self::validate_destination(image, selection, destination, options.band_indexes())?;
        Ok(Self {
            image,
            options,
            compressed_file_bytes,
            selection,
            destination,
        })
    }

    pub(crate) fn validate_destination(
        image: Jpeg2000ImageSpec,
        selection: Jpeg2000Selection,
        destination: Jpeg2000DestinationSpec,
        indexes: Option<&[u32]>,
    ) -> Result<()> {
        let window = selection.window;
        let bands = BandSelection::new(
            image.components,
            indexes,
            window.width(),
            window.height(),
            image.dtype,
            usize::MAX,
        )?;
        if destination.width != window.width()
            || destination.height != window.height()
            || destination.components != bands.output_bands()
            || destination.dtype != image.dtype
        {
            return Err(Error::InvalidArgument(
                "JPEG2000 destination shape/dtype does not match the selected source window".into(),
            ));
        }
        Ok(())
    }

    pub const fn image(&self) -> Jpeg2000ImageSpec {
        self.image
    }

    pub const fn options(&self) -> &Jpeg2000PrepareOptions {
        &self.options
    }

    pub const fn compressed_file_bytes(&self) -> usize {
        self.compressed_file_bytes
    }

    pub const fn selection(&self) -> Jpeg2000Selection {
        self.selection
    }

    pub const fn destination(&self) -> Jpeg2000DestinationSpec {
        self.destination
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> Jpeg2000ImageSpec {
        Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(0, 0, 130, 98).unwrap(), 4, 8, 5).unwrap()
    }

    fn options(max_compressed_bytes: usize) -> Jpeg2000PrepareOptions {
        Jpeg2000PrepareOptions::new(
            0x1000,
            0x2000,
            Jpeg2000BackendPolicy::NvImageCodec,
            max_compressed_bytes,
            Jpeg2000ScratchLimit::Unknown,
            Jpeg2000ScratchLimit::Unknown,
        )
        .unwrap()
    }

    fn destination(width: usize, height: usize, extent: usize) -> Result<Jpeg2000DestinationSpec> {
        Jpeg2000DestinationSpec::new(width, height, 4, DataType::U8, width * 4 + 16, 4, 1, extent)
    }

    #[test]
    fn selected_resolution_uses_ceil_division_and_local_coordinates() {
        let selected =
            Jpeg2000Selection::new(image(), 1, Some(Window::new(7, 5, 13, 11).unwrap())).unwrap();
        assert_eq!(
            (selected.resolution_width(), selected.resolution_height()),
            (65, 49)
        );
        assert_eq!(selected.window().as_array(), [7, 5, 13, 11]);
    }

    #[test]
    fn full_selected_resolution_is_derived_without_shift_overflow() {
        let large = Jpeg2000ImageSpec::new(
            Jpeg2000ReferenceGrid::new(0, 0, usize::MAX, usize::MAX).unwrap(),
            1,
            16,
            2,
        )
        .unwrap();
        let selected = Jpeg2000Selection::new(large, 1, None).unwrap();
        assert_eq!(selected.resolution_width(), usize::MAX / 2 + 1);
        assert_eq!(selected.resolution_height(), usize::MAX / 2 + 1);

        let many_levels = Jpeg2000ImageSpec::new(
            Jpeg2000ReferenceGrid::new(0, 0, usize::MAX, usize::MAX).unwrap(),
            1,
            16,
            u32::MAX,
        )
        .unwrap();
        let selected = Jpeg2000Selection::new(many_levels, u32::MAX - 1, None).unwrap();
        assert_eq!(selected.resolution_width(), 1);
        assert_eq!(selected.resolution_height(), 1);
    }

    #[test]
    fn selected_resolution_uses_reference_grid_bounds_for_nonzero_origins() {
        let offset =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(3, 5, 130, 98).unwrap(), 1, 8, 5)
                .unwrap();
        let selected = Jpeg2000Selection::new(offset, 1, None).unwrap();
        let bounds = selected.resolution_bounds();
        assert_eq!(
            (
                bounds.x_origin(),
                bounds.y_origin(),
                bounds.x_limit(),
                bounds.y_limit()
            ),
            (2, 3, 65, 49)
        );
        assert_eq!(
            (selected.resolution_width(), selected.resolution_height()),
            (63, 46)
        );
        assert_ne!(selected.resolution_width(), (offset.width() + 1) / 2);
    }

    #[test]
    fn preparation_rejects_null_context_and_zero_capacity() {
        for (context, stream, capacity) in [(0, 3, 1), (1, 3, 0)] {
            assert!(Jpeg2000PrepareOptions::new(
                context,
                stream,
                Jpeg2000BackendPolicy::DirectNvJpeg2000,
                capacity,
                Jpeg2000ScratchLimit::Unknown,
                Jpeg2000ScratchLimit::Unknown,
            )
            .is_err());
        }
    }

    #[test]
    fn unknown_scratch_is_distinct_from_explicit_zero() {
        assert_eq!(Jpeg2000ScratchLimit::Unknown.capacity_bytes(), None);
        assert!(!Jpeg2000ScratchLimit::Unknown.is_known());
        assert!(Jpeg2000ScratchLimit::explicit(0).is_err());
        let known = Jpeg2000ScratchLimit::explicit(4096).unwrap();
        assert_eq!(known.capacity_bytes(), Some(4096));
        assert!(known.is_known());
        assert!(Jpeg2000PrepareOptions::new(
            1,
            3,
            Jpeg2000BackendPolicy::NvImageCodec,
            1,
            Jpeg2000ScratchLimit::Explicit { capacity_bytes: 0 },
            Jpeg2000ScratchLimit::Unknown,
        )
        .is_err());
    }

    #[test]
    fn selection_rejects_unknown_resolution_and_reduced_grid_overrun() {
        assert!(Jpeg2000Selection::new(image(), 5, None).is_err());
        assert!(
            Jpeg2000Selection::new(image(), 1, Some(Window::new(64, 48, 2, 2).unwrap()),).is_err()
        );
    }

    #[test]
    fn destination_requires_packed_components_and_full_addressed_extent() {
        for components in [5usize, 9, 17, 16385, 21000] {
            let row = 37 * components + 13;
            let extent = row * 22 + 37 * components;
            assert_eq!(
                Jpeg2000DestinationSpec::new(
                    37,
                    23,
                    components,
                    DataType::U8,
                    row,
                    components,
                    1,
                    extent
                )
                .unwrap()
                .minimum_extent_bytes(),
                extent
            );
            assert!(matches!(
                Jpeg2000DestinationSpec::new(
                    37,
                    23,
                    components,
                    DataType::U8,
                    row,
                    components,
                    1,
                    extent - 1
                ),
                Err(Error::Buffer(_))
            ));
        }
        assert!(matches!(
            Jpeg2000DestinationSpec::new(
                1,
                1,
                usize::MAX,
                DataType::U16,
                usize::MAX,
                usize::MAX,
                2,
                usize::MAX
            ),
            Err(Error::Buffer(_))
        ));
        assert!(Jpeg2000DestinationSpec::new(13, 11, 4, DataType::F32, 208, 16, 4, 2288).is_err());
        assert!(Jpeg2000DestinationSpec::new(13, 11, 4, DataType::U8, 68, 8, 1, 748).is_err());
        assert!(destination(13, 11, 731).is_err());
        let valid = destination(13, 11, 732).unwrap();
        assert_eq!(valid.minimum_extent_bytes(), 732);
        assert_eq!(valid.layout(), Layout::PitchedBip);
    }

    #[test]
    fn read_spec_enforces_compressed_limit_and_selected_output() {
        let selected =
            Jpeg2000Selection::new(image(), 1, Some(Window::new(7, 5, 13, 11).unwrap())).unwrap();
        let output = destination(13, 11, 732).unwrap();
        assert!(
            Jpeg2000PreparedReadSpec::new(image(), options(99), 100, selected, output).is_err()
        );
        let wrong = destination(12, 11, 688).unwrap();
        assert!(
            Jpeg2000PreparedReadSpec::new(image(), options(100), 100, selected, wrong).is_err()
        );
        let valid =
            Jpeg2000PreparedReadSpec::new(image(), options(100), 100, selected, output).unwrap();
        assert_eq!(valid.compressed_file_bytes(), 100);

        let other_image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(0, 0, 131, 98).unwrap(), 4, 8, 5)
                .unwrap();
        let other_selection = Jpeg2000Selection::new(other_image, 0, None).unwrap();
        let other_output = destination(131, 98, 131 * 4 * 98 + 16 * 97).unwrap();
        assert!(Jpeg2000PreparedReadSpec::new(
            image(),
            options(100),
            100,
            other_selection,
            other_output,
        )
        .is_err());
    }

    #[test]
    fn automatic_resolution_uses_strict_threshold_on_each_fractional_axis() {
        let above = f64::from_bits(50.0_f64.to_bits() + 1);
        assert_eq!(auto_discard_level([50.0, 50.0], [30, 30], 6).unwrap(), 0);
        assert_eq!(auto_discard_level([above, above], [30, 30], 6).unwrap(), 1);
        assert_eq!(auto_discard_level([above, 50.0], [30, 30], 6).unwrap(), 0);
        assert_eq!(auto_discard_level([2048.0; 2], [256; 2], 6).unwrap(), 3);
        for spans in [[0.0, 1.0], [f64::NAN, 1.0], [1.0, f64::INFINITY]] {
            assert!(matches!(
                auto_discard_level(spans, [1; 2], 2),
                Err(Error::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn rejection_values_are_stable_and_automatic_policy_is_absent() {
        assert_eq!(Jpeg2000BackendPolicy::NvImageCodec as u32, 1);
        assert_eq!(Jpeg2000BackendPolicy::DirectNvJpeg2000 as u32, 2);
        assert_eq!(Jpeg2000RejectionReason::None as u32, 0);
        assert_eq!(Jpeg2000RejectionReason::BackendRejected as u32, 16);
        assert_eq!(
            Jpeg2000RejectionReason::ScratchBoundUnavailable.as_str(),
            "scratch-bound-unavailable"
        );
    }

    #[test]
    fn pointer_free_rejections_cannot_mutate_destination_storage() {
        let sentinel = vec![0xa5_u8; 1024];
        let before = sentinel.clone();
        let selected = Jpeg2000Selection::new(image(), 1, None).unwrap();
        assert!(Jpeg2000DestinationSpec::new(
            selected.resolution_width(),
            selected.resolution_height(),
            4,
            DataType::U8,
            selected.resolution_width() * 4,
            4,
            1,
            1,
        )
        .is_err());
        assert_eq!(sentinel, before);

        let valid_extent = selected.resolution_width() * selected.resolution_height() * 4;
        let output = Jpeg2000DestinationSpec::new(
            selected.resolution_width(),
            selected.resolution_height(),
            4,
            DataType::U8,
            selected.resolution_width() * 4,
            4,
            1,
            valid_extent,
        )
        .unwrap();
        assert!(
            Jpeg2000PreparedReadSpec::new(image(), options(99), 100, selected, output,).is_err()
        );
        assert_eq!(sentinel, before);
    }

    #[test]
    fn singleton_destination_strides_preserve_error_classes() {
        let single = Jpeg2000DestinationSpec::new(6, 4, 1, DataType::U16, 12, 2, 48, 48);
        assert!(single.is_ok());
        for strides in [(12, 2, 0), (0, 2, 48), (12, 0, 48)] {
            assert!(matches!(
                Jpeg2000DestinationSpec::new(
                    6,
                    4,
                    1,
                    DataType::U16,
                    strides.0,
                    strides.1,
                    strides.2,
                    48
                ),
                Err(Error::Buffer(_))
            ));
        }
        assert!(matches!(
            Jpeg2000DestinationSpec::new(6, 4, 1, DataType::U16, 12, 2, 48, 47),
            Err(Error::Buffer(_))
        ));
        let planes = Jpeg2000DestinationSpec::new(6, 4, 3, DataType::U16, 12, 2, 48, 144).unwrap();
        assert_eq!(planes.layout(), Layout::TightlyPackedBsq);
        assert!(matches!(
            Jpeg2000DestinationSpec::new(6, 4, 3, DataType::U16, 12, 2, 48, 143),
            Err(Error::Buffer(_))
        ));
    }

    #[test]
    fn selected_read_accepts_repeated_pitched_planes_with_exact_extent() {
        let selection =
            Jpeg2000Selection::new(image(), 1, Some(Window::new(7, 5, 4, 3).unwrap())).unwrap();
        let output = Jpeg2000DestinationSpec::new(4, 3, 5, DataType::U8, 8, 1, 24, 116).unwrap();
        let indexes = [4, 1, 4, 2, 1];
        let options = options(256).with_band_indexes(&indexes).unwrap();
        assert!(Jpeg2000PreparedReadSpec::new(image(), options, 256, selection, output).is_ok());
        assert!(matches!(
            Jpeg2000PreparedReadSpec::validate_destination(image(), selection, output, Some(&[5])),
            Err(Error::InvalidArgument(_))
        ));
    }
}
