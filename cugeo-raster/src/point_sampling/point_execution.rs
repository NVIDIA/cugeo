// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{PointCoordinates, PointSampleReceipt};
use crate::band_selection::BandSelection;
use crate::cuda::{self, CudaEvent};
use crate::raster_grid::AffineCoordinates;
use crate::{CudaBipAllocation, CudaBipAllocationPlan, DataType};
use crate::{Error, Result};
use std::ffi::c_void;
use std::sync::Arc;

const POINT_BATCH: usize = 4096;
const DECODE_WAVE: usize = 8;
const DECODE_BYTES: usize = 64 << 20;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Pixel {
    column: usize,
    row: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mapping {
    output_row: usize,
    source_offset: usize,
}

#[repr(C)]
struct Classify {
    xy: *const c_void,
    pixels: *mut c_void,
    output: *mut c_void,
    inverse: [f64; 6],
    count: usize,
    start: usize,
    width: usize,
    height: usize,
    row_stride: usize,
    axis_stride: usize,
    bands: usize,
    coordinate_type: u32,
    output_type: u32,
    fill: f64,
}

extern "C" {
    fn cugeo_raster_point_classify_impl(params: *const Classify, stream: usize) -> i32;
    fn cugeo_raster_point_gather_impl(
        arena: *const c_void,
        mapping: *const Mapping,
        bands: *const u32,
        count: usize,
        band_count: usize,
        dtype: u32,
        output: *mut c_void,
        stream: usize,
    ) -> i32;
}

struct Grid {
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
    inverse: [f64; 6],
    fill: f64,
    selection: BandSelection,
}

impl Grid {
    fn new(
        width: usize,
        height: usize,
        bands: usize,
        dtype: DataType,
        georeference: Option<&crate::io::Georeference>,
        indexes: Option<&[u32]>,
    ) -> Result<Self> {
        let transform = georeference.and_then(|g| g.transform()).ok_or_else(|| {
            Error::Unsupported("missing capability: point sampling requires a stored affine".into())
        })?;
        let inverse = AffineCoordinates::new(transform)?.inverse()?.coefficients();
        let selection = BandSelection::new(bands, indexes, 1, 1, dtype, usize::MAX)?;
        let declaration = georeference.and_then(|g| g.nodata());
        let native_type: crate::NativeSampleType = dtype.into();
        let fill = native_type.normalize_nodata(declaration).0.unwrap_or(0.0);
        Ok(Self {
            width,
            height,
            bands,
            dtype,
            inverse,
            fill,
            selection,
        })
    }
}

// At most eight owners are retained; boxing adds an allocation per decode unit.
#[allow(clippy::large_enum_variant)]
enum Decode {
    #[cfg(feature = "nvtiff")]
    Tiff(crate::NvTiffDecode),
    #[cfg(feature = "nvtiff")]
    TiffBatch(crate::nvtiff::NvTiffBatchExecution<'static>),
    #[cfg(feature = "nvjpeg2k")]
    Jpeg2000(crate::jpeg2000_batch::PendingBatch),
}

impl Decode {
    fn close(&mut self) -> Result<usize> {
        match self {
            #[cfg(feature = "nvtiff")]
            Self::Tiff(value) => value.close().map(|_| 0),
            #[cfg(feature = "nvtiff")]
            Self::TiffBatch(value) => value.close().map(|_| 0),
            #[cfg(feature = "nvjpeg2k")]
            Self::Jpeg2000(value) => value.complete().map(|r| r.decode_count),
            #[cfg(not(any(feature = "nvtiff", feature = "nvjpeg2k")))]
            _ => unreachable!(),
        }
    }
}

/// Context-bound pending sample operation. Query observes the final gather;
/// wait also observes decoder errors. Close drains only this operation's stream
/// and decoder owners, then frees scratch. Failed close retains owners for retry.
/// Device inputs/output and the borrowed context/stream outlive successful close.
pub struct PointSampleExecution {
    context: usize,
    stream: usize,
    creator_pid: u32,
    event: CudaEvent,
    recorded: bool,
    closed: bool,
    decodes: Vec<Decode>,
    allocations: Vec<CudaBipAllocation>,
    mapping: Vec<Mapping>,
    band_map: Vec<u32>,
    receipt: PointSampleReceipt,
}

impl PointSampleExecution {
    fn new(stream: usize, count: usize) -> Result<Self> {
        let context = cuda::current_context().map_err(|error| match error {
            Error::CudaUnavailable(message) => {
                Error::Unsupported(format!("missing capability: {message}"))
            }
            error => error,
        })?;
        cuda::require_stream(context, stream)?;
        Ok(Self {
            context,
            stream,
            creator_pid: std::process::id(),
            event: CudaEvent::create(context, "create point sample event")?,
            recorded: false,
            closed: false,
            decodes: Vec::new(),
            allocations: Vec::new(),
            mapping: Vec::new(),
            band_map: Vec::new(),
            receipt: PointSampleReceipt {
                point_count: count,
                ..Default::default()
            },
        })
    }

    fn allocate(&mut self, bytes: usize) -> Result<*mut u8> {
        let allocation = CudaBipAllocationPlan::new(
            self.context,
            bytes.max(1),
            1,
            1,
            DataType::U8,
            1,
            usize::MAX,
        )?
        .allocate()?;
        let pointer = allocation.as_ptr() as *mut u8;
        self.receipt.scratch_bytes = add(self.receipt.scratch_bytes, bytes)?;
        self.receipt.scratch_allocation_count += 1;
        self.allocations.push(allocation);
        Ok(pointer)
    }

    fn require_context(&self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.creator_pid, "point sampling")?;
        cuda::require_context(self.context)
    }

    pub fn query(&mut self) -> Result<bool> {
        self.require_context()?;
        if self.closed {
            return Ok(true);
        }
        self.event.query("query point sample gather")
    }

    pub fn wait(&mut self) -> Result<()> {
        self.require_context()?;
        if self.closed {
            return Ok(());
        }
        if self.recorded {
            self.event.wait("wait for point sample gather")?;
        } else {
            cuda::check(
                unsafe { cuda::synchronize(self.stream as *mut c_void) },
                "drain partially submitted point sample",
            )?;
        }
        for decode in &mut self.decodes {
            self.receipt.decode_units += decode.close()?;
        }
        self.decodes.clear();
        Ok(())
    }

    pub fn receipt(&self) -> PointSampleReceipt {
        self.receipt
    }

    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.wait()?;
        self.event
            .close_current("wait point samples", "close point sample event")?;
        for allocation in &mut self.allocations {
            allocation.close()?;
        }
        self.allocations.clear();
        self.closed = true;
        Ok(())
    }

    fn fence(&mut self) -> Result<()> {
        self.event
            .record(self.stream, "record point sample completion")?;
        self.recorded = true;
        Ok(())
    }

    fn gather(
        &mut self,
        grid: &Grid,
        arena: *mut u8,
        device_mapping: *mut u8,
        device_bands: *mut u8,
        output: *mut c_void,
    ) -> Result<()> {
        let bytes = mul(self.mapping.len(), std::mem::size_of::<Mapping>())?;
        cuda::cuda_copy_async(
            device_mapping.cast(),
            self.mapping.as_ptr().cast(),
            bytes,
            1,
            self.stream,
            "upload point gather mapping",
        )?;
        self.receipt.mapping_host_to_device_bytes =
            add(self.receipt.mapping_host_to_device_bytes, bytes)?;
        cuda::check(
            unsafe {
                cugeo_raster_point_gather_impl(
                    arena.cast(),
                    device_mapping.cast(),
                    device_bands.cast(),
                    self.mapping.len(),
                    grid.selection.output_bands(),
                    grid.dtype as u32,
                    output,
                    self.stream,
                )
            },
            "gather point samples",
        )?;
        self.fence()
    }
}

impl Drop for PointSampleExecution {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        crate::process_affinity::abort_if_inherited(self.creator_pid);
        let Ok(guard) = cuda::activate_context(self.context) else {
            std::process::abort();
        };
        if self.close().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
    }
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&v| v <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("point sampling byte count overflows".into()))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Error::ResourceLimit("point sampling byte count overflows".into()))
}

struct Workspace {
    pixels: *mut u8,
    mapping: *mut u8,
    bands: *mut u8,
    arena: *mut u8,
    arena_bytes: usize,
    host_pixels: Vec<Pixel>,
}

fn prepare(
    grid: &Grid,
    xy: PointCoordinates,
    output: *mut c_void,
    extent: usize,
    arena_bytes: usize,
    stream: usize,
) -> Result<(PointSampleExecution, Workspace)> {
    let span = xy.validate()?;
    let needed = mul(
        mul(xy.count, grid.selection.output_bands())?,
        grid.dtype.size(),
    )?;
    if extent < needed
        || (needed != 0 && output.is_null())
        || output as usize % grid.dtype.size() != 0
    {
        return Err(Error::Buffer(
            "point output must cover packed (N,bands) samples".into(),
        ));
    }
    let mut execution = PointSampleExecution::new(stream, xy.count)?;
    if span != 0 {
        cuda::require_device_buffer(execution.context, xy.pointer as usize, span)?;
    }
    if needed != 0 {
        cuda::require_device_buffer(execution.context, output as usize, needed)?;
    }
    let count = xy.count.min(POINT_BATCH);
    let mut workspace = Workspace {
        pixels: std::ptr::null_mut(),
        mapping: std::ptr::null_mut(),
        bands: std::ptr::null_mut(),
        arena: std::ptr::null_mut(),
        arena_bytes,
        host_pixels: vec![Pixel::default(); count],
    };
    if count != 0 {
        workspace.pixels = execution.allocate(mul(count, std::mem::size_of::<Pixel>())?)?;
        workspace.mapping = execution.allocate(mul(count, std::mem::size_of::<Mapping>())?)?;
        workspace.bands = execution.allocate(mul(grid.selection.output_bands(), 4)?)?;
        execution.band_map = (0..grid.selection.output_bands())
            .map(|i| grid.selection.source_index(i).expect("validated band map"))
            .collect();
        cuda::cuda_copy_async(
            workspace.bands.cast(),
            execution.band_map.as_ptr().cast(),
            mul(execution.band_map.len(), 4)?,
            1,
            stream,
            "upload sample bands",
        )?;
        execution.receipt.mapping_host_to_device_bytes = mul(execution.band_map.len(), 4)?;
    }
    Ok((execution, workspace))
}

fn classify(
    execution: &mut PointSampleExecution,
    workspace: &mut Workspace,
    grid: &Grid,
    xy: PointCoordinates,
    output: *mut c_void,
    start: usize,
) -> Result<usize> {
    if execution.recorded || !execution.decodes.is_empty() {
        execution.wait()?;
    }
    let count = (xy.count - start).min(POINT_BATCH);
    execution.recorded = false;
    let params = Classify {
        xy: xy.pointer,
        pixels: workspace.pixels.cast(),
        output,
        inverse: grid.inverse,
        count,
        start,
        width: grid.width,
        height: grid.height,
        row_stride: xy.row_stride_bytes,
        axis_stride: xy.axis_stride_bytes,
        bands: grid.selection.output_bands(),
        coordinate_type: xy.element_bytes,
        output_type: grid.dtype as u32,
        fill: grid.fill,
    };
    cuda::check(
        unsafe { cugeo_raster_point_classify_impl(&params, execution.stream) },
        "classify point coordinates",
    )?;
    let bytes = mul(count, std::mem::size_of::<Pixel>())?;
    cuda::cuda_copy_async(
        workspace.host_pixels.as_mut_ptr().cast(),
        workspace.pixels.cast(),
        bytes,
        2,
        execution.stream,
        "read bounded classified point positions",
    )?;
    execution.fence()?;
    execution
        .event
        .wait("observe point classification for source planning")?;
    execution.receipt.point_batches += 1;
    execution.receipt.planning_device_to_host_bytes =
        add(execution.receipt.planning_device_to_host_bytes, bytes)?;
    Ok(count)
}

/// Submit TIFF point sampling over the qualified native nvTIFF profiles.
/// Indexes are one-based, ordered and repeatable; None selects all bands.
/// Missing affine/codec/profile is Unsupported. No mask or calibration applies.
/// Capacity held by another pending owner returns WouldBlock; complete or close
/// that owner before retrying. Only this operation's scratch reuse waits.
///
/// # Safety
/// Coordinates and packed output are disjoint live device allocations in the
/// current context, retained through execution close; the stream/context outlive it.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sample_tiff(
    dataset: Arc<crate::io::Dataset>,
    xy: PointCoordinates,
    indexes: Option<&[u32]>,
    output: *mut c_void,
    extent: usize,
    stream: usize,
) -> Result<PointSampleExecution> {
    #[cfg(not(feature = "nvtiff"))]
    {
        let _ = (dataset, xy, indexes, output, extent, stream);
        Err(Error::Unsupported(
            "missing capability: point sampling requires nvtiff".into(),
        ))
    }
    #[cfg(feature = "nvtiff")]
    {
        tiff(dataset, xy, indexes, output, extent, stream)
    }
}

#[cfg(feature = "nvtiff")]
unsafe fn tiff(
    dataset: Arc<crate::io::Dataset>,
    xy: PointCoordinates,
    indexes: Option<&[u32]>,
    output: *mut c_void,
    extent: usize,
    stream: usize,
) -> Result<PointSampleExecution> {
    crate::nvtiff::validate_qualified_nvtiff_dataset(dataset.info())?;
    let image = dataset.image_info(0)?;
    let dtype = image
        .legacy_dtype()
        .ok_or_else(|| Error::Unsupported("missing capability: TIFF sampling dtype".into()))?;
    let grid = Grid::new(
        image.width(),
        image.height(),
        image.bands(),
        dtype,
        Some(dataset.info().georeference()),
        indexes,
    )?;
    let tile_width = image.tile_width().unwrap_or(grid.width);
    let tiled = image.is_tiled();
    let tile_height = image
        .tile_height()
        .or(image.rows_per_strip())
        .unwrap_or(grid.height)
        .min(grid.height);
    let unit_bytes = mul(
        mul(tile_width, tile_height)?,
        mul(grid.bands, dtype.size())?,
    )?;
    let unit_count = mul(
        grid.width.div_ceil(tile_width),
        grid.height.div_ceil(tile_height),
    )?;
    let slots = (DECODE_BYTES / unit_bytes.max(1))
        .clamp(1, DECODE_WAVE)
        .min(unit_count);
    let (mut execution, mut workspace) =
        prepare(&grid, xy, output, extent, mul(slots, unit_bytes)?, stream)?;
    let mut bindings = Vec::new();
    for _ in 0..slots {
        bindings.push(crate::NvTiffPrepared::from_dataset(
            Arc::clone(&dataset),
            0,
            None,
            stream,
            None,
        )?);
    }
    let batch_decode = !tiled && bindings[0].supports_batch();
    let wave_slots = if batch_decode {
        slots
    } else {
        slots.min(bindings[0].decoder_slots())
    };
    for start in (0..xy.count).step_by(POINT_BATCH) {
        let count = classify(&mut execution, &mut workspace, &grid, xy, output, start)?;
        let mut groups = std::collections::BTreeMap::<(usize, usize), Vec<usize>>::new();
        for (i, pixel) in workspace.host_pixels[..count].iter().enumerate() {
            if pixel.column != usize::MAX {
                groups
                    .entry((pixel.row / tile_height, pixel.column / tile_width))
                    .or_default()
                    .push(i);
            }
        }
        let groups: Vec<_> = groups.into_iter().collect();
        if !groups.is_empty() && workspace.arena.is_null() {
            workspace.arena = execution.allocate(workspace.arena_bytes)?;
        }
        let mut cursor = 0;
        while cursor < groups.len() {
            execution.wait()?;
            execution.mapping.clear();
            execution.recorded = false;
            let mut submitted = 0;
            let mut requests = Vec::new();
            for (slot, ((ty, tx), points)) in groups[cursor..].iter().take(wave_slots).enumerate() {
                let x = tx * tile_width;
                let y = ty * tile_height;
                let w = tile_width.min(grid.width - x);
                let h = tile_height.min(grid.height - y);
                let bytes = mul(mul(w, h)?, mul(grid.bands, dtype.size())?)?;
                if !batch_decode {
                    let decode = bindings[slot].enqueue(
                        Some([x, y, w, h]),
                        workspace.arena.add(slot * unit_bytes).cast(),
                        bytes,
                        w,
                        h,
                        grid.bands,
                        w * grid.bands * dtype.size(),
                        grid.bands * dtype.size(),
                        dtype.size(),
                        dtype as u32,
                        stream,
                    );
                    match decode {
                        Ok(decode) => execution.decodes.push(Decode::Tiff(decode)),
                        Err(Error::WouldBlock) if submitted != 0 => break,
                        Err(error) => return Err(error),
                    }
                } else {
                    let view = crate::RasterViewMut::from_raw(
                        workspace.arena.add(slot * unit_bytes),
                        bytes,
                        w,
                        h,
                        grid.bands,
                        w * grid.bands * dtype.size(),
                        grid.bands * dtype.size(),
                        dtype.size(),
                        dtype,
                        crate::memory::Residency::CudaDevice,
                    )?;
                    requests.push(crate::device_read::DeviceReadRequest::new(
                        slot as u64,
                        0,
                        crate::Window::new(x, y, w, h)?,
                        view,
                    ));
                }
                submitted += 1;
                execution.receipt.decode_units += 1;
                execution.receipt.decoded_bytes = add(execution.receipt.decoded_bytes, bytes)?;
                for &i in points {
                    let pixel = workspace.host_pixels[i];
                    execution.mapping.push(Mapping {
                        output_row: start + i,
                        source_offset: slot * unit_bytes
                            + ((pixel.row - y) * w + pixel.column - x) * grid.bands * dtype.size(),
                    });
                }
            }
            if batch_decode {
                execution
                    .decodes
                    .push(Decode::TiffBatch(bindings[0].enqueue_batch(requests)?));
            }
            execution.gather(
                &grid,
                workspace.arena,
                workspace.mapping,
                workspace.bands,
                output,
            )?;
            cursor += submitted;
        }
    }
    execution.fence()?;
    Ok(execution)
}

/// Submit native-resolution JPEG2000 point sampling through the shared native
/// tile-reusing batch owner, retaining its compressed snapshot and pool.
/// Semantics, errors and lifetime obligations match [`sample_tiff`].
///
/// # Safety
/// Coordinates/output and context/stream satisfy [`sample_tiff`]'s requirements.
pub unsafe fn sample_jpeg2000(
    source: &crate::Jpeg2000Source,
    xy: PointCoordinates,
    indexes: Option<&[u32]>,
    output: *mut c_void,
    extent: usize,
    stream: usize,
) -> Result<PointSampleExecution> {
    #[cfg(not(feature = "nvjpeg2k"))]
    {
        let _ = (source, xy, indexes, output, extent, stream);
        Err(Error::Unsupported(
            "missing capability: point sampling requires nvjpeg2k".into(),
        ))
    }
    #[cfg(feature = "nvjpeg2k")]
    {
        use crate::jpeg2000_batch::{
            BatchSubmission, Jpeg2000BatchLayout, Jpeg2000BatchOptions, Jpeg2000BatchOutputSpec,
        };
        let info = source.info();
        let grid = Grid::new(
            info.width,
            info.height,
            info.components,
            info.dtype,
            source.georeference(),
            indexes,
        )?;
        let batch = xy.count.min(POINT_BATCH);
        let pixel_bytes = mul(grid.bands, grid.dtype.size())?;
        let (mut execution, mut workspace) =
            prepare(&grid, xy, output, extent, mul(batch, pixel_bytes)?, stream)?;
        execution.receipt.decoded_bytes = usize::MAX;
        let _pool = match crate::jpeg2000_pool::lookup_default()? {
            crate::jpeg2000_pool::PoolAcquisition::Acquired(pool) => pool,
            crate::jpeg2000_pool::PoolAcquisition::WouldBlock => return Err(Error::WouldBlock),
        };
        for start in (0..xy.count).step_by(POINT_BATCH) {
            let count = classify(&mut execution, &mut workspace, &grid, xy, output, start)?;
            let mut windows = Vec::new();
            execution.mapping.clear();
            for (i, pixel) in workspace.host_pixels[..count].iter().enumerate() {
                if pixel.column == usize::MAX {
                    continue;
                }
                execution.mapping.push(Mapping {
                    output_row: start + i,
                    source_offset: windows.len() * pixel_bytes,
                });
                windows.push(crate::Window::new(pixel.column, pixel.row, 1, 1)?);
            }
            if windows.is_empty() {
                continue;
            }
            if workspace.arena.is_null() {
                workspace.arena = execution.allocate(workspace.arena_bytes)?;
            }
            execution.recorded = false;
            let destination = Jpeg2000BatchOutputSpec::new(
                workspace.arena,
                windows.len(),
                1,
                1,
                grid.bands,
                grid.dtype.into(),
                pixel_bytes,
                pixel_bytes,
                pixel_bytes,
                grid.dtype.size(),
                mul(batch, pixel_bytes)?,
                Jpeg2000BatchLayout::Bip,
            )?;
            let options = Jpeg2000BatchOptions {
                context: execution.context,
                stream,
                max_compressed_bytes: usize::MAX,
                device_scratch: crate::Jpeg2000ScratchLimit::Unknown,
                pinned_scratch: crate::Jpeg2000ScratchLimit::Unknown,
                decoder_lanes: 0,
                arena_capacity_bytes: 0,
                native_capacity_bytes: 0,
            };
            let pending = match crate::jpeg2000_batch::submit_batch(
                source,
                &windows,
                destination,
                options,
                None,
                None,
            )? {
                BatchSubmission::Submitted(pending) => pending,
                BatchSubmission::Busy(_) => return Err(Error::WouldBlock),
            };
            execution.decodes.push(Decode::Jpeg2000(pending));
            execution.gather(
                &grid,
                workspace.arena,
                workspace.mapping,
                workspace.bands,
                output,
            )?;
        }
        execution.fence()?;
        Ok(execution)
    }
}
