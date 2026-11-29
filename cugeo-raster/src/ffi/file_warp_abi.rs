// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::write_json;
use super::*;
use crate::{FileWarp, FileWarpOptions, FileWarpReceipt};

pub(super) unsafe fn source_aliases<T>(
    source: *const CFileSource,
    control: *const T,
    count: usize,
) -> bool {
    if count == 0 {
        return false;
    }
    let Some(source) = source.as_ref() else {
        return false;
    };
    match source.kind {
        1 => {
            let handle = source.handle.cast::<NativeRasterSource>();
            ffi_opaque_alias(handle, control) || raw_ranges_overlap(handle, 1, control, count)
        }
        2 => {
            let handle = source.handle.cast::<Jpeg2000Source>();
            ffi_opaque_alias(handle, control) || raw_ranges_overlap(handle, 1, control, count)
        }
        _ => false,
    }
}

pub(super) unsafe fn source_ref<'a>(
    source: *const CFileSource,
) -> Result<crate::FileWarpSource<'a>> {
    let source = source
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("file source is null".into()))?;
    abi(
        source.abi_size,
        std::mem::size_of::<CFileSource>(),
        "file source",
    )?;
    if source.handle.is_null() {
        return Err(Error::InvalidArgument("file source handle is null".into()));
    }
    match source.kind {
        1 => Ok(crate::FileWarpSource::Tiff(
            source
                .handle
                .cast::<NativeRasterSource>()
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("TIFF file source is null".into()))?
                .clone(),
        )),
        2 => {
            let source = source
                .handle
                .cast::<Jpeg2000Source>()
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("JPEG2000 file source is null".into()))?;
            source.require_process()?;
            Ok(crate::FileWarpSource::Jpeg2000(source))
        }
        _ => Err(Error::InvalidArgument("unknown file source codec".into())),
    }
}

// The C handle boxes this owner; variant storage needs no additional allocation.
#[allow(clippy::large_enum_variant)]
pub enum FileExecution {
    Host(FileWarpReceipt),
    #[cfg(feature = "cuda")]
    Cuda(crate::FileWarpCudaExecution<'static>),
    #[cfg(feature = "cuda")]
    Geolocation(super::geolocation::GeolocationFileExecution),
}

impl FileExecution {
    fn receipt(&self) -> Result<&FileWarpReceipt> {
        Ok(match self {
            Self::Host(receipt) => receipt,
            #[cfg(feature = "cuda")]
            Self::Cuda(execution) => execution.receipt(),
            #[cfg(feature = "cuda")]
            Self::Geolocation(execution) => {
                execution.validate()?;
                execution.native.receipt()
            }
        })
    }
    #[cfg(feature = "cuda")]
    fn device(&mut self) -> Result<Option<&mut crate::FileWarpCudaExecution<'static>>> {
        Ok(match self {
            Self::Host(_) => None,
            Self::Cuda(execution) => Some(execution),
            Self::Geolocation(execution) => {
                execution.validate()?;
                Some(&mut execution.native)
            }
        })
    }
}

pub(super) unsafe fn request<'a>(
    options: *const CFileWarpOptions,
    indexes: *const u32,
    index_count: usize,
) -> Result<(FileWarpOptions, Option<&'a [u32]>)> {
    let options = options
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("file options are null".into()))?;
    abi(
        options.abi_size,
        std::mem::size_of::<CFileWarpOptions>(),
        "file warp options",
    )?;
    if options.flags & !1 != 0 {
        return Err(Error::InvalidArgument("unknown file warp flags".into()));
    }
    let indexes = if indexes.is_null() {
        if index_count != 0 {
            return Err(Error::Buffer("file indexes are null".into()));
        }
        None
    } else {
        if index_count == 0 {
            return Err(Error::InvalidArgument("file indexes are empty".into()));
        }
        let bytes = index_count
            .checked_mul(4)
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| Error::Buffer("file index extent overflows".into()))?;
        if indexes as usize % 4 != 0 || (indexes as usize).checked_add(bytes).is_none() {
            return Err(Error::Buffer(
                "file indexes are unaligned or overflow".into(),
            ));
        }
        Some(slice::from_raw_parts(indexes, index_count))
    };
    Ok((
        FileWarpOptions {
            memory_budget_bytes: options.memory_budget_bytes,
            preferred_tile: crate::TileShape {
                width: options.preferred_width,
                height: options.preferred_height,
            },
            minimum_tile: crate::TileShape {
                width: options.minimum_width,
                height: options.minimum_height,
            },
            trace: options.flags & 1 != 0,
            retained_auxiliary_bytes: options.retained_auxiliary_bytes,
            retained_creation_bytes: options.retained_creation_bytes,
        },
        indexes,
    ))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_create(
    geometry: *const Arc<ReprojectPlan>,
    source: *const CFileSource,
    image_index: usize,
    indexes: *const u32,
    index_count: usize,
    options: *const CFileWarpOptions,
    output: *mut *mut Arc<FileWarp>,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, source)
        || ffi_error_aliases(error, output)
        || raw_ranges_overlap(source, 1, output, 1)
        || source_aliases(source, error, 1)
        || source_aliases(source, output, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file warp output is null".into()))?;
        let geometry = geometry
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("file geometry is null".into()))?;
        let source = source_ref(source)?;
        let (options, indexes) = request(options, indexes, index_count)?;
        *output = Box::into_raw(Box::new(Arc::new(FileWarp::new(
            geometry.clone(),
            source,
            image_index,
            indexes,
            options,
        )?)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_close(
    owner: *mut *mut Arc<FileWarp>,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(owner, error, "file warp slot is null", release_file)
}
unsafe extern "C" fn release_file(owner: *mut Arc<FileWarp>) {
    release_boxed(owner);
}

pub(super) fn retained(known: u32, bytes: usize) -> Result<Option<usize>> {
    match known {
        0 if bytes == 0 => Ok(None),
        1 => Ok(Some(bytes)),
        _ => Err(Error::InvalidArgument(
            "retained output knowledge/bytes disagree".into(),
        )),
    }
}

pub(super) unsafe fn file_io<'a>(io: *const CWarpIo) -> Result<&'a CWarpIo> {
    let io = io
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("file warp IO is null".into()))?;
    abi(io.abi_size, std::mem::size_of::<CWarpIo>(), "file warp IO")?;
    if io.reserved != 0
        || io.destination_x != 0
        || io.destination_y != 0
        || !io.source.data.is_null()
        || io.source.extent_bytes != 0
        || io.source.width != 0
        || io.source.height != 0
        || io.source.bands != 0
        || io.source.row_stride_bytes != 0
        || io.source.pixel_stride_bytes != 0
        || io.source.band_stride_bytes != 0
        || io.source.dtype != 0
        || !io.source_validity.is_null()
        || io.source_validity_bytes != 0
    {
        return Err(Error::InvalidArgument(
            "file warp requires empty source IO and a complete destination".into(),
        ));
    }
    Ok(io)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_host(
    owner: *const Arc<FileWarp>,
    io: *const CWarpIo,
    retained_output_known: u32,
    retained_output_bytes: usize,
    output: *mut *mut FileExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file execution output is null".into()))?;
        let owner = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("file warp is null".into()))?;
        let io = file_io(io)?;
        let destination = raster_mut(&io.destination)?;
        let validity = optional_slice_mut(
            io.destination_validity,
            io.destination_validity_bytes,
            "file destination validity",
        )?;
        let count = destination
            .width
            .checked_mul(destination.height)
            .ok_or_else(|| Error::ResourceLimit("file status count overflows".into()))?;
        if io.status.is_null()
            || io.status_bytes < count
            || count > isize::MAX as usize
            || (io.status as usize).checked_add(count).is_none()
        {
            return Err(Error::Buffer(
                "file status is null, short or overflowing".into(),
            ));
        }
        let status = slice::from_raw_parts_mut(io.status, count);
        match owner.execute_host(
            destination,
            validity,
            status,
            retained(retained_output_known, retained_output_bytes)?,
        ) {
            Ok(receipt) => {
                *output = Box::into_raw(Box::new(FileExecution::Host(receipt)));
                Ok(())
            }
            Err(failure) => {
                *output = Box::into_raw(Box::new(FileExecution::Host(*failure.receipt)));
                Err(failure.error)
            }
        }
    })
}

fn window(window: crate::window::PixelWindow) -> [usize; 4] {
    [window.x, window.y, window.width, window.height]
}

struct Receipt<'a>(&'a FileWarpReceipt);
struct Waves<'a>(&'a [crate::FileWarpWave]);
struct Wave<'a>(&'a crate::FileWarpWave);

impl serde::Serialize for Wave<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("destination", &window(self.0.destination))?;
        map.serialize_entry("source", &self.0.source.map(window))?;
        map.serialize_entry("decoded_bytes", &self.0.decoded_bytes)?;
        map.serialize_entry("decode_working_bytes", &self.0.decode_working_bytes)?;
        map.serialize_entry("known_peak_bytes", &self.0.known_peak_bytes)?;
        map.end()
    }
}

impl serde::Serialize for Waves<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for wave in self.0 {
            seq.serialize_element(&Wave(wave))?;
        }
        seq.end()
    }
}

impl serde::Serialize for Receipt<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let r = self.0;
        let mut map = serializer.serialize_map(None)?;
        macro_rules! fields {
            ($($field:ident),* $(,)?) => { $(map.serialize_entry(stringify!($field), &r.$field)?;)* };
        }
        fields!(
            complete,
            cancelled,
            requested_pixels,
            submitted_pixels,
            completed_pixels,
            wave_count,
            split_count,
            resource_retry_count,
            known_peak_bytes,
            retained_output_bytes,
            retained_auxiliary_bytes,
            source_metadata,
            controller_creation,
            geometry_creation,
            grid_creation,
            working_peak_bytes,
            decoded_bytes,
            source_codec,
            codec_known_peak_bytes,
            codec_device_copy_bytes,
            codec_host_to_device_bytes,
            host_to_device_bytes,
            device_to_host_bytes,
            host_wait_count,
            foreign_host_bytes,
            foreign_device_bytes,
            foreign_pinned_bytes,
            retained_coordinate_bytes,
            external_coordinate_span_bytes
        );
        map.serialize_entry(
            "last_rejected_destination",
            &r.last_rejected_destination.map(window),
        )?;
        map.serialize_entry("last_rejected_source", &r.last_rejected_source.map(window))?;
        map.serialize_entry("retained_external_source_bytes", &None::<usize>)?;
        map.serialize_entry("waves", &r.waves.as_deref().map(Waves))?;
        map.end()
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_execution_receipt(
    owner: *const FileExecution,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        let r = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("file execution is null".into()))?
            .receipt()?;
        write_json(&Receipt(r), buffer, capacity, required)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_execution_compute(
    owner: *const FileExecution,
    output: *mut CComputeReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_compute_receipt_output(output)?;
        let owner = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("file execution is null".into()))?;
        let receipt =
            owner.receipt()?.compute.as_ref().ok_or_else(|| {
                Error::InvalidArgument("file execution has no sampled wave".into())
            })?;
        *output = compute_receipt_value(receipt);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_execution_close(
    owner: *mut *mut FileExecution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file execution slot is null".into()))?;
        if owner.is_null() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if let Some(execution) = (**owner).device()? {
            execution.close()?;
        }
        release_boxed(*owner);
        *owner = ptr::null_mut();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_cuda(
    owner: *const Arc<FileWarp>,
    io: *const CWarpIo,
    retained_output_known: u32,
    retained_output_bytes: usize,
    stream: usize,
    output: *mut *mut FileExecution,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file execution output is null".into()))?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                owner,
                io,
                retained_output_known,
                retained_output_bytes,
                stream,
                output,
            );
            Err(Error::CudaUnavailable(
                "file warp requires the cuda feature".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let owner = owner
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("file warp is null".into()))?;
            let io = file_io(io)?;
            let destination =
                layout_copy_raster_mut(&io.destination, Residency::CudaDevice, "file destination")?;
            match owner.enqueue_cuda(
                destination,
                io.status,
                io.status_bytes,
                io.destination_validity,
                io.destination_validity_bytes,
                retained(retained_output_known, retained_output_bytes)?,
                stream,
            ) {
                Ok(execution) => {
                    *output = Box::into_raw(Box::new(FileExecution::Cuda(execution)));
                    Ok(())
                }
                Err(failure) => {
                    *output = Box::into_raw(Box::new(FileExecution::Host(*failure.receipt)));
                    Err(failure.error)
                }
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_execution_query(
    owner: *mut FileExecution,
    complete: *mut u32,
    error: *mut CError,
) -> u32 {
    if !complete.is_null() {
        *complete = 0;
    }
    call(error, || {
        let complete = complete
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file complete is null".into()))?;
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file execution is null".into()))?;
        #[cfg(feature = "cuda")]
        {
            *complete = match owner.device()? {
                Some(execution) => u32::from(execution.query()?),
                None => 1,
            };
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = owner;
            *complete = 1;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_file_warp_execution_wait(
    owner: *mut FileExecution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("file execution is null".into()))?;
        #[cfg(feature = "cuda")]
        if let Some(execution) = owner.device()? {
            execution.wait()?;
        }
        #[cfg(not(feature = "cuda"))]
        let _ = owner;
        Ok(())
    })
}

#[cfg(test)]
mod receipt_tests {
    use super::*;

    #[test]
    fn caller_sized_receipt_preserves_every_wave_and_rejects_short_storage() {
        let waves: Vec<_> = (0..257)
            .map(|i| crate::FileWarpWave {
                destination: crate::PixelWindow {
                    x: i * 3,
                    y: 7,
                    width: 3,
                    height: 2,
                },
                source: (i % 2 == 0).then_some(crate::PixelWindow {
                    x: i * 5,
                    y: 11,
                    width: 5,
                    height: 4,
                }),
                decoded_bytes: i * 13,
                decode_working_bytes: i * 17,
                known_peak_bytes: i * 19,
            })
            .collect();
        let owner = FileExecution::Host(FileWarpReceipt {
            complete: true,
            cancelled: false,
            requested_pixels: 257 * 6,
            submitted_pixels: 257 * 6,
            completed_pixels: 257 * 6,
            wave_count: waves.len(),
            split_count: 5,
            resource_retry_count: 7,
            last_rejected_destination: Some(waves[3].destination),
            last_rejected_source: waves[4].source,
            known_peak_bytes: 123456,
            working_peak_bytes: 123000,
            retained_output_bytes: None,
            retained_auxiliary_bytes: 0,
            source_metadata: None,
            controller_creation: None,
            geometry_creation: None,
            grid_creation: None,
            decoded_bytes: 56789,
            source_codec: "tiff",
            codec_known_peak_bytes: 0,
            codec_device_copy_bytes: 0,
            codec_host_to_device_bytes: Some(0),
            host_to_device_bytes: 70000,
            device_to_host_bytes: 10000,
            host_wait_count: 37,
            foreign_host_bytes: None,
            foreign_device_bytes: Some(0),
            foreign_pinned_bytes: None,
            retained_coordinate_bytes: 128,
            external_coordinate_span_bytes: 256,
            waves: Some(waves),
            compute: None,
        });
        let mut required = usize::MAX;
        unsafe {
            assert_eq!(
                cugeo_raster_file_warp_execution_receipt(
                    &owner,
                    std::ptr::null_mut(),
                    0,
                    &mut required,
                    std::ptr::null_mut()
                ),
                0
            );
            assert!(required > 1);
            let mut buffer = vec![99_u8; required + 1];
            assert_eq!(
                cugeo_raster_file_warp_execution_receipt(
                    &owner,
                    buffer.as_mut_ptr().cast(),
                    required - 1,
                    &mut required,
                    std::ptr::null_mut()
                ),
                Code::Buffer as u32
            );
            assert_eq!(buffer[0], 0);
            assert!(buffer[1..].iter().all(|&byte| byte == 99));
            assert_eq!(
                cugeo_raster_file_warp_execution_receipt(
                    &owner,
                    buffer.as_mut_ptr().cast(),
                    required,
                    &mut required,
                    std::ptr::null_mut()
                ),
                0
            );
            assert_eq!(buffer[required - 1], 0);
            assert_eq!(buffer[required], 99);
            let value: serde_json::Value = serde_json::from_slice(&buffer[..required - 1]).unwrap();
            let rows = value["waves"].as_array().unwrap();
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row["destination"], serde_json::json!([i * 3, 7, 3, 2]));
                assert_eq!(
                    row["source"],
                    if i % 2 == 0 {
                        serde_json::json!([i * 5, 11, 5, 4])
                    } else {
                        serde_json::Value::Null
                    }
                );
                assert_eq!(row["decoded_bytes"], i * 13);
                assert_eq!(row["decode_working_bytes"], i * 17);
                assert_eq!(row["known_peak_bytes"], i * 19);
            }
            assert_eq!(rows.len(), 257);
            assert_eq!(
                value["last_rejected_destination"],
                serde_json::json!([9, 7, 3, 2])
            );
            assert_eq!(
                value["last_rejected_source"],
                serde_json::json!([20, 11, 5, 4])
            );
            assert_eq!(value["completed_pixels"], 257 * 6);
            assert_eq!(value["submitted_pixels"], 257 * 6);
            assert_eq!(value["requested_pixels"], 257 * 6);
            assert_eq!(value["cancelled"], false);
            assert_eq!(value["resource_retry_count"], 7);
            assert_eq!(value["retained_coordinate_bytes"], 128);
            assert_eq!(value["external_coordinate_span_bytes"], 256);
            assert_eq!(value["foreign_host_bytes"], serde_json::Value::Null);
            assert_eq!(value["foreign_device_bytes"], 0);
            assert_eq!(
                value["retained_external_source_bytes"],
                serde_json::Value::Null
            );
        }
    }
}
