// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(in crate::ffi) fn prepared_layout_copy_options(
    options: &CPreparedLayoutCopyOptionsV1,
) -> Result<PreparedLayoutCopyOptions> {
    validate_v1_header(
        options.abi_size,
        std::mem::size_of::<CPreparedLayoutCopyOptionsV1>(),
        options.flags,
        "prepared_layout_copy_options_v1",
    )?;
    validate_zero_reserved(&options.reserved, "prepared_layout_copy_options_v1")?;
    let policy = match options.policy {
        1 => PreparedLayoutCopyPolicy::Auto,
        2 => PreparedLayoutCopyPolicy::Serial,
        3 => PreparedLayoutCopyPolicy::RequireThreaded,
        value => {
            return Err(Error::InvalidArgument(format!(
                "prepared layout-copy policy code {value} is invalid"
            )))
        }
    };
    PreparedLayoutCopyOptions::new(
        policy,
        options.max_workers as usize,
        usize::try_from(options.parallel_threshold_bytes).map_err(|_| {
            Error::InvalidArgument("prepared layout-copy parallel threshold exceeds size_t".into())
        })?,
        usize::try_from(options.memory_budget_bytes).map_err(|_| {
            Error::InvalidArgument("prepared layout-copy memory budget exceeds size_t".into())
        })?,
    )
}

pub(in crate::ffi) fn prepared_layout_copy_memory_value(
    memory: PreparedLayoutCopyMemoryInfo,
    c_owner_is_heap_allocated: bool,
) -> CPreparedLayoutCopyMemoryV1 {
    CPreparedLayoutCopyMemoryV1 {
        abi_size: std::mem::size_of::<CPreparedLayoutCopyMemoryV1>() as u32,
        flags: 0,
        route: memory.route() as u32,
        worker_count: memory.worker_count() as u32,
        worker_thread_count: memory.worker_thread_count() as u32,
        worker_stack_count: memory.worker_stack_count() as u32,
        memory_resource: 1,
        requested_byte_accounting_is_exact: u32::from(memory.requested_byte_accounting_is_exact()),
        allocator_bytes_are_exact: 0,
        allocator_bytes_are_measured: u32::from(memory.allocator_bytes_are_measured()),
        owner_control_requested_bytes: memory.owner_control_requested_bytes() as u64,
        worker_stack_bytes: memory.worker_stack_bytes() as u64,
        worker_handle_requested_bytes: memory.worker_handle_requested_bytes() as u64,
        shared_control_requested_bytes: memory.shared_control_requested_bytes() as u64,
        queue_requested_bytes: memory.queue_requested_bytes() as u64,
        retained_allocation_count: (memory.retained_heap_allocation_count()
            + usize::from(c_owner_is_heap_allocated)) as u64,
        retained_heap_requested_bytes: (memory.retained_heap_requested_bytes()
            + if c_owner_is_heap_allocated {
                memory.owner_control_requested_bytes()
            } else {
                0
            }) as u64,
        total_retained_host_requested_bytes: memory.total_retained_host_requested_bytes() as u64,
        minimum_memory_budget_bytes: memory.minimum_memory_budget_bytes() as u64,
        required_alignment: memory.required_alignment() as u64,
        reserved: [0; 4],
    }
}

pub(in crate::ffi) fn prepared_layout_copy_receipt_value(
    receipt: PreparedLayoutCopyReceipt,
) -> CPreparedLayoutCopyReceiptV1 {
    CPreparedLayoutCopyReceiptV1 {
        abi_size: std::mem::size_of::<CPreparedLayoutCopyReceiptV1>() as u32,
        flags: 0,
        route: receipt.route() as u32,
        worker_count: receipt.worker_count() as u32,
        copy: layout_copy_receipt_value(receipt.copy()),
        retained_host_requested_bytes: receipt.retained_host_requested_bytes() as u64,
        retained_host_high_water_bytes: receipt.retained_host_high_water_bytes() as u64,
        execution_allocation_count: receipt.execution_allocation_count() as u64,
        execution_allocated_bytes: receipt.execution_allocated_bytes() as u64,
        memory_resource: 1,
        requested_byte_accounting_is_exact: 1,
        allocator_bytes_are_exact: 0,
        allocator_bytes_are_measured: 0,
        reserved: [0; 4],
    }
}

pub(in crate::ffi) fn optional_ffi_byte_span<T>(
    pointer: *const T,
    name: &str,
) -> Result<Option<FfiByteSpan>> {
    if pointer.is_null() {
        Ok(None)
    } else {
        ffi_byte_span(pointer, 1, name)
    }
}

/// Reject every alias that can be established without treating malformed IO
/// fields as ordinary validation. Output records must remain untouched on an
/// alias rejection, but must be initialized before later descriptor, option,
/// capacity, and plan-state failures. A null or overflowing raster extent is
/// therefore left to the complete view preflight after output initialization.
pub(in crate::ffi) fn preflight_prepared_layout_copy_aliases(
    io: Option<&CLayoutCopyIoV1>,
    controls: &[(Option<FfiByteSpan>, &str)],
) -> Result<()> {
    for (index, (control, name)) in controls.iter().enumerate() {
        let Some(control) = control else {
            continue;
        };
        for (other, other_name) in &controls[index + 1..] {
            if other.is_some_and(|other| control.overlaps(other)) {
                return Err(Error::Buffer(format!("{name} overlaps {other_name}")));
            }
        }
    }

    let Some(io) = io else {
        return Ok(());
    };
    let source_span = layout_copy_extent_span(&io.source, "layout-copy source").ok();
    let destination_span = layout_copy_extent_span(&io.destination, "layout-copy destination").ok();
    for (control, name) in controls {
        let Some(control) = control else {
            continue;
        };
        if source_span.is_some_and(|source| control.overlaps(source))
            || destination_span.is_some_and(|destination| control.overlaps(destination))
        {
            return Err(Error::Buffer(format!(
                "{name} overlaps layout-copy raster storage"
            )));
        }
    }
    Ok(())
}

pub(in crate::ffi) unsafe fn prepared_layout_copy_error_aliases(
    error: *mut CError,
    io: *const CLayoutCopyIoV1,
    extra_controls: &[Option<FfiByteSpan>],
) -> bool {
    contain_panic(|| {
        let Some(error_span) = ffi_byte_span(error, 1, "prepared layout-copy error")
            .ok()
            .flatten()
        else {
            return false;
        };
        if extra_controls
            .iter()
            .flatten()
            .any(|span| span.overlaps(error_span))
        {
            return true;
        }
        let io_span = ffi_byte_span(io, 1, "layout-copy IO").ok().flatten();
        if io_span.is_some_and(|span| span.overlaps(error_span)) {
            return true;
        }
        let Some(_io_span) = io_span else {
            return false;
        };
        let Some(io) = io.as_ref() else {
            return false;
        };
        [
            layout_copy_extent_span(&io.source, "layout-copy source"),
            layout_copy_extent_span(&io.destination, "layout-copy destination"),
        ]
        .into_iter()
        .flatten()
        .any(|span| span.overlaps(error_span))
    })
    .unwrap_or(false)
}

pub(in crate::ffi) unsafe fn initialize_prepared_layout_copy_memory_output(
    memory: *mut CPreparedLayoutCopyMemoryV1,
) -> Result<()> {
    unsafe {
        initialize_versioned_output(memory, "prepared_layout_copy_memory_v1", |value| {
            value.reserved == [0; 4]
        })
    }
}

pub(in crate::ffi) unsafe fn initialize_prepared_layout_copy_receipt_output(
    receipt: *mut CPreparedLayoutCopyReceiptV1,
) -> Result<()> {
    if receipt.is_null() {
        return Err(Error::InvalidArgument(
            "prepared layout-copy receipt is null".into(),
        ));
    }
    let outer_abi_size = unsafe { ptr::read(ptr::addr_of!((*receipt).abi_size)) };
    abi(
        outer_abi_size,
        std::mem::size_of::<CPreparedLayoutCopyReceiptV1>(),
        "prepared_layout_copy_receipt_v1",
    )?;
    let copy_abi_size = unsafe { ptr::read(ptr::addr_of!((*receipt).copy.abi_size)) };
    abi(
        copy_abi_size,
        std::mem::size_of::<CLayoutCopyReceiptV1>(),
        "prepared_layout_copy_receipt_v1.copy",
    )?;

    let outer_flags = unsafe { ptr::read(ptr::addr_of!((*receipt).flags)) };
    let outer_reserved = unsafe { ptr::read(ptr::addr_of!((*receipt).reserved)) };
    let copy_flags = unsafe { ptr::read(ptr::addr_of!((*receipt).copy.flags)) };
    let copy_reserved = unsafe { ptr::read(ptr::addr_of!((*receipt).copy.reserved)) };
    unsafe { ptr::write_bytes(receipt, 0, 1) };
    unsafe {
        ptr::write(
            ptr::addr_of_mut!((*receipt).abi_size),
            std::mem::size_of::<CPreparedLayoutCopyReceiptV1>() as u32,
        )
    };
    unsafe {
        ptr::write(
            ptr::addr_of_mut!((*receipt).copy.abi_size),
            std::mem::size_of::<CLayoutCopyReceiptV1>() as u32,
        )
    };

    if outer_flags != 0 {
        return Err(Error::InvalidArgument(
            "prepared_layout_copy_receipt_v1.flags must be zero".into(),
        ));
    }
    if outer_reserved != [0; 4] {
        return Err(Error::InvalidArgument(
            "prepared_layout_copy_receipt_v1.reserved fields must be zero".into(),
        ));
    }
    if copy_flags != 0 {
        return Err(Error::InvalidArgument(
            "prepared_layout_copy_receipt_v1.copy.flags must be zero".into(),
        ));
    }
    if copy_reserved != [0; 4] {
        return Err(Error::InvalidArgument(
            "prepared_layout_copy_receipt_v1.copy.reserved fields must be zero".into(),
        ));
    }
    Ok(())
}

pub(in crate::ffi) unsafe fn prepared_layout_copy_views(
    io: &CLayoutCopyIoV1,
) -> Result<(RasterView<'_>, RasterViewMut<'_>)> {
    validate_v1_header(
        io.abi_size,
        std::mem::size_of::<CLayoutCopyIoV1>(),
        io.flags,
        "layout_copy_io_v1",
    )?;
    validate_zero_reserved(&io.reserved, "layout_copy_io_v1")?;
    let source_residency = raster_residency(io.source_residency, "source")?;
    let destination_residency = raster_residency(io.destination_residency, "destination")?;
    Ok((
        unsafe {
            layout_copy_raster_ref(&io.source, source_residency, "layout-copy source raster")?
        },
        unsafe {
            layout_copy_raster_mut(
                &io.destination,
                destination_residency,
                "layout-copy destination raster",
            )?
        },
    ))
}

pub(in crate::ffi) unsafe fn allocate_prepared_layout_copy_owner(
    plan: PreparedLayoutCopyHost,
) -> Result<*mut CPreparedLayoutCopyHost> {
    let layout = std::alloc::Layout::new::<CPreparedLayoutCopyHost>();
    let pointer = unsafe { std::alloc::alloc(layout) }.cast::<CPreparedLayoutCopyHost>();
    if pointer.is_null() {
        return Err(Error::ResourceLimit(
            "prepared layout-copy owner allocation failed".into(),
        ));
    }
    unsafe { pointer.write(CPreparedLayoutCopyHost { plan }) };
    Ok(pointer)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_prepared_layout_copy_host_memory_v1(
    io: *const CLayoutCopyIoV1,
    options: *const CPreparedLayoutCopyOptionsV1,
    memory: *mut CPreparedLayoutCopyMemoryV1,
    error: *mut CError,
) -> u32 {
    if unsafe {
        prepared_layout_copy_error_aliases(
            error,
            io,
            &[
                ffi_byte_span(options, 1, "prepared layout-copy options")
                    .ok()
                    .flatten(),
                ffi_byte_span(memory, 1, "prepared layout-copy memory")
                    .ok()
                    .flatten(),
            ],
        )
    } {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let controls = [
            (
                optional_ffi_byte_span(io, "layout-copy IO")?,
                "layout-copy IO",
            ),
            (
                optional_ffi_byte_span(options, "prepared layout-copy options")?,
                "prepared layout-copy options",
            ),
            (
                optional_ffi_byte_span(memory, "prepared layout-copy memory")?,
                "prepared layout-copy memory",
            ),
        ];
        let io_ref = io.as_ref();
        preflight_prepared_layout_copy_aliases(io_ref, &controls)?;
        unsafe { initialize_prepared_layout_copy_memory_output(memory)? };
        let io = io_ref.ok_or_else(|| Error::InvalidArgument("layout-copy IO is null".into()))?;
        let options = options.as_ref().ok_or_else(|| {
            Error::InvalidArgument("prepared layout-copy options are null".into())
        })?;
        let options = prepared_layout_copy_options(options)?;
        let (source, destination) = unsafe { prepared_layout_copy_views(io)? };
        let result = PreparedLayoutCopyHost::memory_info_for(&source, &destination, options)?;
        *memory = prepared_layout_copy_memory_value(result, true);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_prepared_layout_copy_host_create_v1(
    io: *const CLayoutCopyIoV1,
    options: *const CPreparedLayoutCopyOptionsV1,
    output: *mut *mut CPreparedLayoutCopyHost,
    memory: *mut CPreparedLayoutCopyMemoryV1,
    error: *mut CError,
) -> u32 {
    if unsafe {
        prepared_layout_copy_error_aliases(
            error,
            io,
            &[
                ffi_byte_span(options, 1, "prepared layout-copy options")
                    .ok()
                    .flatten(),
                ffi_byte_span(output, 1, "prepared layout-copy owner output")
                    .ok()
                    .flatten(),
                ffi_byte_span(memory, 1, "prepared layout-copy memory")
                    .ok()
                    .flatten(),
            ],
        )
    } {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let controls = [
            (
                optional_ffi_byte_span(io, "layout-copy IO")?,
                "layout-copy IO",
            ),
            (
                optional_ffi_byte_span(options, "prepared layout-copy options")?,
                "prepared layout-copy options",
            ),
            (
                optional_ffi_byte_span(output, "prepared layout-copy owner output")?,
                "prepared layout-copy owner output",
            ),
            (
                optional_ffi_byte_span(memory, "prepared layout-copy memory")?,
                "prepared layout-copy memory",
            ),
        ];
        let io_ref = io.as_ref();
        preflight_prepared_layout_copy_aliases(io_ref, &controls)?;
        if let Some(output) = output.as_mut() {
            *output = ptr::null_mut();
        }
        unsafe { initialize_prepared_layout_copy_memory_output(memory)? };
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "prepared layout-copy owner output is null".into(),
            ));
        }
        let io = io_ref.ok_or_else(|| Error::InvalidArgument("layout-copy IO is null".into()))?;
        let options_ref = options.as_ref().ok_or_else(|| {
            Error::InvalidArgument("prepared layout-copy options are null".into())
        })?;
        let options = prepared_layout_copy_options(options_ref)?;
        let (source, destination) = unsafe { prepared_layout_copy_views(io)? };
        let plan = PreparedLayoutCopyHost::new(&source, &destination, options)?;
        let memory_value = prepared_layout_copy_memory_value(plan.memory_info(), true);
        let owner = unsafe { allocate_prepared_layout_copy_owner(plan)? };
        *memory = memory_value;
        *output = owner;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_prepared_layout_copy_host_execute_v1(
    prepared: *const CPreparedLayoutCopyHost,
    io: *const CLayoutCopyIoV1,
    receipt: *mut CPreparedLayoutCopyReceiptV1,
    error: *mut CError,
) -> u32 {
    if unsafe {
        prepared_layout_copy_error_aliases(
            error,
            io,
            &[
                ffi_byte_span(prepared, 1, "prepared layout-copy owner")
                    .ok()
                    .flatten(),
                ffi_byte_span(receipt, 1, "prepared layout-copy receipt")
                    .ok()
                    .flatten(),
            ],
        )
    } {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let controls = [
            (
                optional_ffi_byte_span(prepared, "prepared layout-copy owner")?,
                "prepared layout-copy owner",
            ),
            (
                optional_ffi_byte_span(io, "layout-copy IO")?,
                "layout-copy IO",
            ),
            (
                optional_ffi_byte_span(receipt, "prepared layout-copy receipt")?,
                "prepared layout-copy receipt",
            ),
        ];
        let io_ref = io.as_ref();
        preflight_prepared_layout_copy_aliases(io_ref, &controls)?;
        unsafe { initialize_prepared_layout_copy_receipt_output(receipt)? };
        let prepared = prepared
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("prepared layout-copy owner is null".into()))?;
        let io = io_ref.ok_or_else(|| Error::InvalidArgument("layout-copy IO is null".into()))?;
        let (source, destination) = unsafe { prepared_layout_copy_views(io)? };
        let completed = prepared.plan.execute(source, destination)?;
        *receipt = prepared_layout_copy_receipt_value(completed);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_prepared_layout_copy_host_release_v1(
    prepared: *mut CPreparedLayoutCopyHost,
) {
    if prepared.is_null() {
        return;
    }
    unsafe { prepared.drop_in_place() };
    unsafe {
        std::alloc::dealloc(
            prepared.cast::<u8>(),
            std::alloc::Layout::new::<CPreparedLayoutCopyHost>(),
        )
    };
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_prepared_layout_copy_host_close_v1(
    prepared: *mut *mut CPreparedLayoutCopyHost,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        prepared,
        error,
        "prepared host layout copy handle pointer is null",
        cugeo_raster_prepared_layout_copy_host_release_v1,
    )
}
