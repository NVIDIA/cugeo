// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::*;
use super::jpeg2000_batch::{CJpeg2000BatchAvailability, CJpeg2000PendingBatch};
#[cfg(feature = "nvjpeg2k")]
use crate::jpeg2000_pool::{Pool, PoolAcquisition, PoolConfig};

pub struct CJpeg2000Pool {
    #[cfg(feature = "nvjpeg2k")]
    pool: Pool,
}

#[cfg(not(feature = "nvjpeg2k"))]
fn unavailable() -> Error {
    Error::Unsupported("JPEG2000 pools require the nvjpeg2k feature".into())
}

unsafe fn validate_options<'a>(
    options: *const CJpeg2000PoolOptionsV1,
) -> Result<&'a CJpeg2000PoolOptionsV1> {
    let options = options
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 pool options are null".into()))?;
    validate_v1_header(
        options.abi_size,
        std::mem::size_of::<CJpeg2000PoolOptionsV1>(),
        options.flags,
        "jpeg2000_pool_options_v1",
    )?;
    validate_zero_reserved(&options.reserved, "jpeg2000_pool_options_v1")?;
    if options.reserved0 != 0
        || options.context == 0
        || options.device_resource.is_null()
        || options.pinned_resource.is_null()
    {
        return Err(Error::InvalidArgument(
            "JPEG2000 pool requires a context and two resource owners".into(),
        ));
    }
    Ok(options)
}

#[cfg(feature = "nvjpeg2k")]
unsafe fn config(options: &CJpeg2000PoolOptionsV1) -> Result<PoolConfig> {
    PoolConfig::new(
        options.context,
        &(
            memory::clone_memory_resource(options.device_resource)?,
            memory::clone_memory_resource(options.pinned_resource)?,
        ),
        options.decoder_lanes as usize,
        usize::try_from(options.arena_capacity_bytes)
            .map_err(|_| Error::InvalidArgument("pool arena capacity exceeds size_t".into()))?,
        if options.admission.is_null() {
            None
        } else {
            Some(memory::clone_memory_admission(options.admission)?)
        }
        .as_ref(),
    )
}

#[cfg(feature = "nvjpeg2k")]
pub(in crate::ffi) unsafe fn pool_ref<'a>(pool: *const CJpeg2000Pool) -> Result<&'a Pool> {
    let pool = &pool
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 pool is null".into()))?
        .pool;
    pool.require_process()?;
    Ok(pool)
}

unsafe fn acquisition_outputs(status: *mut u32, output: *mut *mut CJpeg2000Pool) -> Result<()> {
    if status.is_null() || output.is_null() || ffi_control_alias(status, output) {
        return Err(Error::InvalidArgument(
            "JPEG2000 pool acquisition outputs are missing or overlap".into(),
        ));
    }
    *status = 0;
    *output = ptr::null_mut();
    Ok(())
}

#[cfg(feature = "nvjpeg2k")]
unsafe fn publish(
    result: PoolAcquisition,
    status: *mut u32,
    output: *mut *mut CJpeg2000Pool,
) -> Result<()> {
    match result {
        PoolAcquisition::WouldBlock => *status = 2,
        PoolAcquisition::Acquired(pool) => {
            *output = Box::into_raw(try_box(CJpeg2000Pool { pool })?);
            *status = 1;
        }
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_create_v1(
    options: *const CJpeg2000PoolOptionsV1,
    status: *mut u32,
    output: *mut *mut CJpeg2000Pool,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, options)
        || ffi_error_aliases(error, status)
        || ffi_error_aliases(error, output)
        || ffi_control_alias(options, status)
        || ffi_control_alias(options, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        acquisition_outputs(status, output)?;
        let options = validate_options(options)?;
        #[cfg(feature = "nvjpeg2k")]
        {
            publish(Pool::create(&config(options)?)?, status, output)
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = options;
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_default_pool_configure_v1(
    options: *const CJpeg2000PoolOptionsV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, options) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let options = validate_options(options)?;
        #[cfg(feature = "nvjpeg2k")]
        {
            crate::jpeg2000_pool::configure_default(&config(options)?)
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = options;
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_default_pool_lookup_v1(
    status: *mut u32,
    output: *mut *mut CJpeg2000Pool,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, status) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        acquisition_outputs(status, output)?;
        #[cfg(feature = "nvjpeg2k")]
        {
            publish(crate::jpeg2000_pool::lookup_default()?, status, output)
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_default_pool_lookup_wait_v1(
    output: *mut *mut CJpeg2000Pool,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 pool output is null".into()))?;
        *output = ptr::null_mut();
        #[cfg(feature = "nvjpeg2k")]
        {
            let pool = crate::jpeg2000_pool::lookup_default_wait()?;
            *output = Box::into_raw(try_box(CJpeg2000Pool { pool })?);
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_clone_v1(
    pool: *const CJpeg2000Pool,
    output: *mut *mut CJpeg2000Pool,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pool)
        || ffi_error_aliases(error, output)
        || ffi_control_alias(pool, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 pool output is null".into()))?;
        *output = ptr::null_mut();
        if pool.is_null() {
            return Err(Error::InvalidArgument("JPEG2000 pool is null".into()));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            *output = Box::into_raw(try_box(CJpeg2000Pool {
                pool: pool_ref(pool)?.clone(),
            })?);
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = pool;
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_get_info_v1(
    pool: *const CJpeg2000Pool,
    output: *mut CJpeg2000PoolInfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pool)
        || ffi_error_aliases(error, output)
        || ffi_control_alias(pool, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(output, "jpeg2000_pool_info_v1", |v| {
            v.flags == 0 && v.reserved0 == 0 && v.reserved.iter().all(|x| *x == 0)
        })?;
        if pool.is_null() {
            return Err(Error::InvalidArgument("JPEG2000 pool is null".into()));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let info = pool_ref(pool)?.info()?;
            (*output).device_resource = memory::memory_resource_info_value(info.device);
            (*output).pinned_resource = memory::memory_resource_info_value(info.pinned);
            (*output).decoder_lanes = info.decoder_lanes as u32;
            (*output).lane_ceiling = info.lane_ceiling as u32;
            (*output).warmed_lanes = info.warmed_lanes as u32;
            (*output).state_capacity = info.state_capacity as u32;
            (*output).warmed_states = info.warmed_states as u32;
            (*output).leased_states = info.leased_states as u32;
            (*output).admission_capacity_bytes = info.admission_capacity_bytes.unwrap_or(0) as u64;
            (*output).pending_banks = info.pending_banks as u32;
            (*output).shutdown = u32::from(info.shutdown);
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = pool;
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_resolve_output_admission_v1(
    pool: *const CJpeg2000Pool,
    budget_bytes: usize,
    requested_owner: *const CMemoryAdmission,
    output_records: usize,
    output: *mut *mut CMemoryAdmission,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pool)
        || ffi_error_aliases(error, requested_owner)
        || ffi_error_aliases(error, output)
        || ffi_control_alias(pool, output)
        || ffi_control_alias(requested_owner, output)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("output admission slot is null".into()))?;
        *output = ptr::null_mut();
        if pool.is_null() || output_records == 0 {
            return Err(Error::InvalidArgument(
                "pool and output record bound are required".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let pool = pool_ref(pool)?;
            let requested = if requested_owner.is_null() {
                None
            } else {
                Some(memory::clone_memory_admission(requested_owner)?)
            };
            let admission = pool.resolve_output_admission(
                (budget_bytes != 0).then_some(budget_bytes),
                requested.as_ref(),
                output_records,
            )?;
            *output = Box::into_raw(try_box(memory::owned_memory_admission(admission)?)?);
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = (budget_bytes, requested_owner);
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_trim_v1(
    pool: *const CJpeg2000Pool,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pool) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if pool.is_null() {
            return Err(Error::InvalidArgument("JPEG2000 pool is null".into()));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            pool_ref(pool)?.trim()
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = pool;
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_shutdown_v1(
    pool: *const CJpeg2000Pool,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pool) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if pool.is_null() {
            return Err(Error::InvalidArgument("JPEG2000 pool is null".into()));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            pool_ref(pool)?.shutdown()
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            let _ = pool;
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_default_pool_shutdown_v1(error: *mut CError) -> u32 {
    call(error, || {
        #[cfg(feature = "nvjpeg2k")]
        {
            crate::jpeg2000_pool::shutdown_default()
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_close_v1(
    pool: *mut *mut CJpeg2000Pool,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot_validated(
        pool,
        error,
        "JPEG2000 pool slot is null",
        release_boxed,
        |value| {
            #[cfg(feature = "nvjpeg2k")]
            {
                value.pool.require_process()
            }
            #[cfg(not(feature = "nvjpeg2k"))]
            {
                let _ = value;
                Ok(())
            }
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_release(pool: *mut CJpeg2000Pool) {
    let mut pool = pool;
    if cugeo_raster_jpeg2000_pool_close_v1(&mut pool, ptr::null_mut()) != 0 {
        std::process::abort();
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn validate_batch_controls(
    pool: *const CJpeg2000Pool,
    source: *const Jpeg2000Source,
    windows: *const CWindow,
    count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
    controls: &[Option<FfiByteSpan>],
) -> Result<()> {
    let inputs = [
        ffi_byte_span(pool, usize::from(!pool.is_null()), "pool")?,
        ffi_byte_span(source, usize::from(!source.is_null()), "source")?,
        ffi_byte_span(
            windows,
            if windows.is_null() { 0 } else { count },
            "windows",
        )?,
        ffi_byte_span(output, usize::from(!output.is_null()), "output")?,
        ffi_byte_span(options, usize::from(!options.is_null()), "options")?,
    ];
    for (index, control) in controls.iter().enumerate() {
        if let Some(control) = control {
            if inputs
                .iter()
                .flatten()
                .any(|input| control.overlaps(*input))
                || controls[..index]
                    .iter()
                    .flatten()
                    .any(|previous| control.overlaps(*previous))
            {
                return Err(Error::InvalidArgument(
                    "JPEG2000 batch control overlaps another argument".into(),
                ));
            }
        }
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_read_many_device_v1(
    pool: *const CJpeg2000Pool,
    source: *const Jpeg2000Source,
    windows: *const CWindow,
    count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
    receipt: *mut CJpeg2000BatchReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pool)
        || ffi_error_aliases(error, source)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, receipt)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        validate_batch_controls(
            pool,
            source,
            windows,
            count,
            output,
            options,
            &[
                ffi_byte_span(receipt, 1, "receipt")?,
                ffi_byte_span(error, usize::from(!error.is_null()), "error")?,
            ],
        )?;
        initialize_versioned_output(receipt, "jpeg2000_batch_receipt_v1", |v| {
            v.flags == 0 && v.reserved.iter().all(|x| *x == 0)
        })?;
        ffi_byte_span(windows, count, "JPEG2000 batch windows")?;
        if pool.is_null() || source.is_null() || output.is_null() || options.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch inputs are null".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let pool = pool_ref(pool)?;
            let (source, windows, output, options, indexes) =
                super::jpeg2000_batch::batch_inputs(source, windows, count, output, options)?;
            let result = pool.read_many(source, &windows, output, options, indexes)?;
            super::jpeg2000_batch::write_receipt(&mut *receipt, result);
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            super::jpeg2000_batch::validate_batch_band_map(options)?;
            Err(unavailable())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_jpeg2000_pool_submit_many_device_v1(
    pool: *const CJpeg2000Pool,
    source: *const Jpeg2000Source,
    windows: *const CWindow,
    count: usize,
    output: *const CJpeg2000BatchOutputV1,
    options: *const CJpeg2000BatchOptionsV1,
    pending: *mut *mut CJpeg2000PendingBatch,
    availability: *mut *mut CJpeg2000BatchAvailability,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, pool)
        || ffi_error_aliases(error, source)
        || ffi_error_aliases(error, output)
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, pending)
        || ffi_error_aliases(error, availability)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        validate_batch_controls(
            pool,
            source,
            windows,
            count,
            output,
            options,
            &[
                ffi_byte_span(pending, usize::from(!pending.is_null()), "pending")?,
                ffi_byte_span(
                    availability,
                    usize::from(!availability.is_null()),
                    "availability",
                )?,
                ffi_byte_span(error, usize::from(!error.is_null()), "error")?,
            ],
        )?;
        initialize_required_handle_pair(pending, availability)?;
        ffi_byte_span(windows, count, "JPEG2000 batch windows")?;
        if pool.is_null() || source.is_null() || output.is_null() || options.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch inputs are null".into(),
            ));
        }
        #[cfg(feature = "nvjpeg2k")]
        {
            let pool = pool_ref(pool)?;
            let (source, windows, output, options, indexes) =
                super::jpeg2000_batch::batch_inputs(source, windows, count, output, options)?;
            match pool.submit(source, &windows, output, options, indexes)? {
                crate::jpeg2000_batch::BatchSubmission::Submitted(owner) => {
                    *pending = Box::into_raw(try_box(CJpeg2000PendingBatch { pending: owner })?);
                }
                crate::jpeg2000_batch::BatchSubmission::Busy(available) => {
                    *availability =
                        Box::into_raw(try_box(CJpeg2000BatchAvailability { available })?);
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "nvjpeg2k"))]
        {
            super::jpeg2000_batch::validate_batch_band_map(options)?;
            Err(unavailable())
        }
    })
}

#[cfg(all(test, not(feature = "nvjpeg2k")))]
mod tests {
    use super::*;

    // Merge tier: optional codec symbols keep a callable host-only contract.
    #[test]
    fn configured_default_operations_without_codec_report_unsupported() {
        unsafe {
            let mut error: CError = std::mem::zeroed();
            let mut status = 0;
            let mut pool = ptr::null_mut();
            assert_eq!(
                cugeo_raster_jpeg2000_default_pool_lookup_v1(&mut status, &mut pool, &mut error),
                Code::Unsupported as u32
            );
            assert_eq!(status, 0);
            assert!(pool.is_null());
            pool = 1_usize as *mut CJpeg2000Pool;
            assert_eq!(
                cugeo_raster_jpeg2000_default_pool_lookup_wait_v1(&mut pool, &mut error),
                Code::Unsupported as u32
            );
            assert!(pool.is_null());
            assert_eq!(
                cugeo_raster_jpeg2000_default_pool_shutdown_v1(&mut error),
                Code::Unsupported as u32
            );
        }
    }
}
