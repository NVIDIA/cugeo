// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_normalize_read_sample_values(
    sample_type: u32,
    has_nodata: u32,
    declaration: f64,
    output: *mut CReadSampleValues,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "read_sample_values", |_: &CReadSampleValues| true)?;
        if has_nodata > 1 {
            return Err(Error::InvalidArgument(
                "nodata boolean must be 0 or 1".into(),
            ));
        }
        let (nodata, fill) = c_native_sample_type(sample_type)?
            .normalize_nodata((has_nodata != 0).then_some(declaration));
        (*output).has_source_nodata = u32::from(nodata.is_some());
        (*output).source_nodata = nodata.unwrap_or(0.0);
        (*output).output_fill = fill;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_dataset_read_window_host(
    dataset: *const NativeRasterSource,
    image_index: u64,
    geometry: *const CReadGeometryRequest,
    interpolation: u32,
    indexes: *const u32,
    index_count: u64,
    destination: *const CNativeRasterV1,
    policy: *const CReadPolicyV1,
    cancellation: *const CReadBatchCancellation,
    output: *mut CScalarReadReceipt,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "scalar_read_receipt", |v: &CScalarReadReceipt| {
            v.reserved.iter().all(|v| *v == 0)
        })?;
        let geometry = geometry::read_geometry_request(geometry)?;
        let count = checked_ffi_count::<u32>(index_count, "source band selection")?;
        let selection = if indexes.is_null() {
            if count != 0 {
                return Err(Error::InvalidArgument("null source band selection".into()));
            }
            None
        } else {
            Some(std::slice::from_raw_parts(indexes, count))
        };
        let mut destination = native_raster_mut(
            destination
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("null read destination".into()))?,
        )?;
        let receipt = dataset::raster_source_ref(dataset)?.read_window_into(
            checked_image_index(image_index)?,
            geometry,
            crate::Interpolation::from_u32(interpolation)?,
            selection,
            &mut destination,
            c_read_policy(policy)?,
            read_batch_cancellation_ref(cancellation),
        )?;
        geometry::fill_read_geometry(&mut (*output).geometry, receipt.sampling.geometry);
        (*output).staging_bytes = receipt.staging_bytes as u64;
        (*output).selection_bytes = receipt.selection_bytes as u64;
        (*output).output_bytes = receipt.output_bytes as u64;
        (*output).sampling_executed = receipt.sampling_executed.into();
        (*output).executed_interpolation = receipt.sampling.interpolation as u32;
        (*output).completion = c_read_batch_completion(receipt.completion);
        if let Some(window) = receipt.sampling.source.filter(|_| {
            receipt
                .decode
                .as_ref()
                .is_some_and(|v| v.decoded_bytes() != 0)
        }) {
            (*output).has_decode = 1;
            (*output).decode_window = CWindow {
                abi_size: std::mem::size_of::<CWindow>() as u32,
                reserved: 0,
                x: window.x(),
                y: window.y(),
                width: window.width(),
                height: window.height(),
            };
        }
        (*output).decode.abi_size = std::mem::size_of::<CReadBatchReceiptV1>() as u32;
        (*output).decode.completion = (*output).completion;
        (*output).decode.execution_memory_resource = C_READ_BATCH_MEMORY_RUST_GLOBAL_ALLOCATOR;
        (*output)
            .decode
            .execution_requested_byte_accounting_is_exact = 1;
        if let Some(decode) = receipt.decode.as_ref() {
            fill_read_batch_receipt(&mut (*output).decode, decode);
        }
        if receipt.completion != crate::io::ReadBatchCompletion::Complete {
            return Err(Error::Io(
                receipt
                    .decode
                    .as_ref()
                    .and_then(|v| v.failure_message())
                    .unwrap_or("scalar read cancelled before sampling")
                    .into(),
            ));
        }
        Ok(())
    })
}
