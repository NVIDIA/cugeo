// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
#[cfg(all(feature = "gds", target_os = "linux"))]
use crate::ffi::common::ERROR_CAPACITY;
#[cfg(all(feature = "gds", target_os = "linux"))]
use std::os::fd::AsRawFd;

#[repr(C)]
#[cfg(feature = "gds")]
struct NativeCuFileReceipt {
    driver_major: u32,
    driver_minor: u32,
    driver_control_flags: u32,
    source_open_flags: u32,
    allow_compat_mode: u32,
    force_compat_mode: u32,
    prefer_io_uring: u32,
    buffer_registered: u32,
    driver_shared: u32,
    destination_device: i32,
    context_switched: u32,
    reserved0: u32,
    destination_context: u64,
    source_device: u64,
    source_inode: u64,
    bytes_read: u64,
    route_total_reads_delta: u64,
    route_read_bytes_delta: u64,
    route_nvfs_reads_delta: u64,
    route_p2p_reads_delta: u64,
    route_posix_reads_delta: u64,
    route_error_reads_delta: u64,
    route_unaligned_reads_delta: u64,
    route_dynamic_reads_delta: u64,
    route_sparse_regions_delta: u64,
    route_inline_regions_delta: u64,
    global_read_ok_delta: u64,
    global_read_error_delta: u64,
    global_read_bytes_delta: u64,
    destination_gpu_uuid: [u8; 16],
}

#[cfg(feature = "gds")]
const _: [(); 200] = [(); std::mem::size_of::<NativeCuFileReceipt>()];

#[cfg(all(feature = "gds", target_os = "linux"))]
extern "C" {
    fn cugeo_raster_cufile_read_fd(
        fd: c_int,
        destination: *mut c_void,
        bytes: usize,
        file_offset: i64,
        receipt: *mut NativeCuFileReceipt,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_read_gds_tile_v1(
    dataset: *const NativeRasterSource,
    image_index: u64,
    block_x: u64,
    block_y: u64,
    destination: *const CRaster,
    receipt: *mut CGdsReadReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, receipt.cast_const())
        || ffi_error_aliases(error, destination)
        || ffi_control_alias(destination, receipt.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(
            receipt,
            "gds_read_receipt_v1",
            |value: &CGdsReadReceiptV1| {
                value.reserved0 == 0
                    && value.reserved1 == 0
                    && value.reserved.iter().all(|reserved| *reserved == 0)
            },
        )?;
        #[cfg(not(all(feature = "gds", target_os = "linux")))]
        {
            let _ = (dataset, image_index, block_x, block_y, destination);
            Err(Error::Unsupported(
                "direct cuFile TIFF reads require the gds feature on Linux".into(),
            ))
        }
        #[cfg(all(feature = "gds", target_os = "linux"))]
        {
            const POST_SUBMISSION_DESTINATION: &str =
                "destination may be partially or completely modified; discard or reinitialize it";
            let source = raster_source_ref(dataset)?;
            let tile = source.gds_tile(
                checked_image_index(image_index)?,
                usize::try_from(block_x)
                    .map_err(|_| Error::InvalidArgument("block_x exceeds size_t".into()))?,
                usize::try_from(block_y)
                    .map_err(|_| Error::InvalidArgument("block_y exceeds size_t".into()))?,
            )?;
            let destination = destination
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("GDS destination is null".into()))?;
            abi(
                destination.abi_size,
                std::mem::size_of::<CRaster>(),
                "GDS destination",
            )?;
            let expected_dtype = match tile.sample_type {
                NativeSampleType::U8 => 1,
                NativeSampleType::U16 => 2,
                NativeSampleType::F32 => 3,
                _ => unreachable!("gds_tile admits three sample types"),
            };
            if destination.dtype != expected_dtype {
                return Err(Error::InvalidArgument(format!(
                    "GDS destination dtype {} differs from source {}",
                    destination.dtype,
                    tile.sample_type.name()
                )));
            }
            let dtype = DataType::from_u32(destination.dtype)?;
            crate::raster::validate_mut_layout(
                destination.data as usize,
                destination.extent_bytes,
                destination.width,
                destination.height,
                destination.bands,
                destination.row_stride_bytes,
                destination.pixel_stride_bytes,
                destination.band_stride_bytes,
                dtype,
            )?;
            let item_bytes = tile.sample_type.size();
            let pixel_bytes = tile
                .bands
                .checked_mul(item_bytes)
                .ok_or_else(|| Error::Buffer("GDS pixel extent overflows".into()))?;
            let row_bytes = tile
                .width
                .checked_mul(pixel_bytes)
                .ok_or_else(|| Error::Buffer("GDS row extent overflows".into()))?;
            let expected_bytes = usize::try_from(tile.byte_count)
                .map_err(|_| Error::Buffer("GDS tile byte count exceeds size_t".into()))?;
            if destination.data.is_null()
                || destination.data as usize % 4096 != 0
                || destination.width != tile.width
                || destination.height != tile.height
                || destination.bands != tile.bands
            {
                return Err(Error::InvalidArgument(
                    "GDS destination must be a 4096-aligned exact packed-BIP tile".into(),
                ));
            }
            if (destination.bands > 1 && destination.band_stride_bytes != item_bytes)
                || destination.pixel_stride_bytes != pixel_bytes
                || destination.row_stride_bytes != row_bytes
            {
                return Err(Error::Unsupported(
                    "GDS destination requires packed-BIP tile storage".into(),
                ));
            }
            if destination.extent_bytes != expected_bytes {
                return Err(Error::InvalidArgument(
                    "GDS destination must declare the exact tile extent".into(),
                ));
            }
            let file_offset = i64::try_from(tile.file_offset)
                .map_err(|_| Error::Unsupported("GDS file offset exceeds off_t".into()))?;
            let mut native = NativeCuFileReceipt {
                driver_major: 0,
                driver_minor: 0,
                driver_control_flags: 0,
                source_open_flags: 0,
                allow_compat_mode: 0,
                force_compat_mode: 0,
                prefer_io_uring: 0,
                buffer_registered: 0,
                driver_shared: 0,
                destination_device: -1,
                context_switched: 0,
                reserved0: 0,
                destination_context: 0,
                source_device: 0,
                source_inode: 0,
                bytes_read: 0,
                route_total_reads_delta: 0,
                route_read_bytes_delta: 0,
                route_nvfs_reads_delta: 0,
                route_p2p_reads_delta: 0,
                route_posix_reads_delta: 0,
                route_error_reads_delta: 0,
                route_unaligned_reads_delta: 0,
                route_dynamic_reads_delta: 0,
                route_sparse_regions_delta: 0,
                route_inline_regions_delta: 0,
                global_read_ok_delta: 0,
                global_read_error_delta: 0,
                global_read_bytes_delta: 0,
                destination_gpu_uuid: [0; 16],
            };
            let mut native_error = [0 as c_char; ERROR_CAPACITY];
            let status = cugeo_raster_cufile_read_fd(
                tile.file.as_raw_fd(),
                destination.data,
                expected_bytes,
                file_offset,
                &mut native,
                native_error.as_mut_ptr(),
                native_error.len(),
            );
            let message = CStr::from_ptr(native_error.as_ptr())
                .to_string_lossy()
                .into_owned();
            if status != 0 {
                return Err(if status == 1 {
                    Error::Unsupported(message)
                } else if status == 2 || status == 3 {
                    Error::CudaUnavailable(message)
                } else {
                    Error::Io(message)
                });
            }
            if (native.source_device, native.source_inode)
                != (tile.source_device, tile.source_inode)
            {
                return Err(Error::Io(
                    format!(
                        "cuFile descriptor identity differs from parser-retained TIFF inode; {POST_SUBMISSION_DESTINATION}"
                    ),
                ));
            }
            if native.bytes_read != tile.byte_count {
                return Err(Error::Io(format!(
                    "cuFile returned an unexpected byte count; {POST_SUBMISSION_DESTINATION}"
                )));
            }
            if native.allow_compat_mode != 0
                || native.force_compat_mode != 0
                || native.prefer_io_uring != 0
                || native.buffer_registered != 1
                || native.destination_device < 0
                || native.destination_context == 0
                || native.route_total_reads_delta != 1
                || native.route_read_bytes_delta != tile.byte_count
                || native.route_nvfs_reads_delta + native.route_p2p_reads_delta != 1
                || native.route_posix_reads_delta != 0
                || native.route_error_reads_delta != 0
                || native.route_unaligned_reads_delta != 0
                || native.route_dynamic_reads_delta != 0
                || native.route_sparse_regions_delta != 0
                || native.route_inline_regions_delta != 0
                || native.global_read_ok_delta != 1
                || native.global_read_error_delta != 0
                || native.global_read_bytes_delta != tile.byte_count
            {
                return Err(Error::Io(
                    format!(
                        "native cuFile receipt lacks exact direct-route proof; {POST_SUBMISSION_DESTINATION}"
                    ),
                ));
            }
            (*receipt).backend = C_GDS_BACKEND_DIRECT_CUFILE;
            (*receipt).dtype = expected_dtype;
            (*receipt).image_index = tile.image_index as u64;
            (*receipt).chunk_index = tile.chunk_index as u64;
            (*receipt).block_x = tile.block_x as u64;
            (*receipt).block_y = tile.block_y as u64;
            (*receipt).file_offset = tile.file_offset;
            (*receipt).storage_read_bytes = native.bytes_read;
            (*receipt).logical_output_bytes = tile.byte_count;
            (*receipt).caller_output_capacity_bytes = destination.extent_bytes as u64;
            (*receipt).width = tile.width as u64;
            (*receipt).height = tile.height as u64;
            (*receipt).bands = tile.bands as u64;
            (*receipt).cufile_driver_major = native.driver_major;
            (*receipt).cufile_driver_minor = native.driver_minor;
            (*receipt).cufile_driver_control_flags = native.driver_control_flags;
            (*receipt).source_open_flags = native.source_open_flags;
            (*receipt).device_complete = 1;
            (*receipt).host_blocking_waits = 1;
            (*receipt).fallback = 0;
            (*receipt).source_device = native.source_device;
            (*receipt).source_inode = native.source_inode;
            (*receipt).cufile_allow_compat_mode = native.allow_compat_mode;
            (*receipt).cufile_force_compat_mode = native.force_compat_mode;
            (*receipt).cufile_prefer_io_uring = native.prefer_io_uring;
            (*receipt).destination_buffer_registered = native.buffer_registered;
            (*receipt).cufile_driver_shared = native.driver_shared;
            (*receipt).destination_device = native.destination_device;
            (*receipt).context_switched = native.context_switched;
            (*receipt).destination_context = native.destination_context;
            (*receipt).route_total_reads_delta = native.route_total_reads_delta;
            (*receipt).route_read_bytes_delta = native.route_read_bytes_delta;
            (*receipt).route_nvfs_reads_delta = native.route_nvfs_reads_delta;
            (*receipt).route_p2p_reads_delta = native.route_p2p_reads_delta;
            (*receipt).route_posix_reads_delta = native.route_posix_reads_delta;
            (*receipt).route_error_reads_delta = native.route_error_reads_delta;
            (*receipt).route_unaligned_reads_delta = native.route_unaligned_reads_delta;
            (*receipt).route_dynamic_reads_delta = native.route_dynamic_reads_delta;
            (*receipt).route_sparse_regions_delta = native.route_sparse_regions_delta;
            (*receipt).route_inline_regions_delta = native.route_inline_regions_delta;
            (*receipt).global_read_ok_delta = native.global_read_ok_delta;
            (*receipt).global_read_error_delta = native.global_read_error_delta;
            (*receipt).global_read_bytes_delta = native.global_read_bytes_delta;
            (*receipt).destination_gpu_uuid = native.destination_gpu_uuid;
            Ok(())
        }
    })
}
