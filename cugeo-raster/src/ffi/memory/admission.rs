// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

unsafe fn admission_ref<'a>(admission: *const CMemoryAdmission) -> Result<&'a CMemoryAdmission> {
    admission
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("memory admission is null".into()))
}

struct CLeaseSlotReservation<'a> {
    slot: &'a CMemoryLease,
    armed: bool,
}

impl CLeaseSlotReservation<'_> {
    unsafe fn publish(mut self, lease: MemoryAdmissionLease) -> *mut CMemoryLease {
        unsafe {
            *self.slot.lease.get() = Some(lease);
            Arc::increment_strong_count(self.slot.owner);
        }
        self.slot.state.store(C_LEASE_ACTIVE, Ordering::Release);
        self.armed = false;
        std::ptr::from_ref(self.slot).cast_mut()
    }
}

impl Drop for CLeaseSlotReservation<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slot.state.store(C_LEASE_EMPTY, Ordering::Release);
        }
    }
}

fn reserve_c_lease_slot(owner: &CMemoryAdmissionOwner) -> Option<CLeaseSlotReservation<'_>> {
    owner.leases.iter().find_map(|slot| {
        slot.state
            .compare_exchange(
                C_LEASE_EMPTY,
                C_LEASE_WRITING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .ok()
            .map(|_| CLeaseSlotReservation { slot, armed: true })
    })
}

unsafe fn try_write_lease(
    owner: &Arc<CMemoryAdmissionOwner>,
    bytes: usize,
    alignment: usize,
    status: *mut u32,
    output: *mut *mut CMemoryLease,
) -> Result<()> {
    let Some(slot) = reserve_c_lease_slot(owner) else {
        owner.admission.note_tracker_would_block(bytes, alignment)?;
        *status = 2;
        return Ok(());
    };
    match owner.admission.try_admit(bytes, alignment)? {
        MemoryAdmissionResult::Acquired(lease) => {
            *output = unsafe { slot.publish(lease) };
            *status = 1;
        }
        MemoryAdmissionResult::WouldBlock => {
            *status = 2;
        }
    }
    Ok(())
}

fn c_admission_owner(
    admission: MemoryAdmission,
    record_capacity: usize,
) -> Result<Arc<CMemoryAdmissionOwner>> {
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(record_capacity)
        .map_err(|_| Error::ResourceLimit("reserve C admission lease table".into()))?;
    slots.resize_with(record_capacity, || CMemoryLease {
        owner: ptr::null(),
        state: std::sync::atomic::AtomicU8::new(C_LEASE_EMPTY),
        lease: std::cell::UnsafeCell::new(None),
    });
    let mut owner = Arc::new(CMemoryAdmissionOwner {
        admission,
        leases: slots.into_boxed_slice(),
    });
    let owner_pointer = Arc::as_ptr(&owner);
    for slot in &mut Arc::get_mut(&mut owner)
        .expect("new admission owner is unique")
        .leases
    {
        slot.owner = owner_pointer;
    }
    Ok(owner)
}

#[cfg(feature = "nvjpeg2k")]
pub(in crate::ffi) fn owned_memory_admission(
    admission: MemoryAdmission,
) -> Result<CMemoryAdmission> {
    let records = admission.info()?.record_capacity;
    Ok(CMemoryAdmission {
        owner: c_admission_owner(admission, records)?,
    })
}

unsafe fn c_lease_info(lease: *const CMemoryLease) -> Result<(usize, usize)> {
    let slot = lease
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("memory lease is null".into()))?;
    slot.state
        .compare_exchange(
            C_LEASE_ACTIVE,
            C_LEASE_READING,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .map_err(|_| Error::InvalidArgument("memory lease is not active".into()))?;
    let result = unsafe {
        (*slot.lease.get())
            .as_ref()
            .map(|lease| (lease.bytes(), lease.alignment()))
            .ok_or_else(|| Error::Internal("active C memory lease has no payload".into()))
    };
    slot.state.store(C_LEASE_ACTIVE, Ordering::Release);
    result
}

unsafe fn close_c_lease(lease: *mut CMemoryLease) -> Result<()> {
    let slot = lease
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("memory lease is null".into()))?;
    slot.state
        .compare_exchange(
            C_LEASE_ACTIVE,
            C_LEASE_CLOSING,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .map_err(|_| Error::InvalidArgument("memory lease is not active".into()))?;
    let Some(mut payload) = (unsafe { (*slot.lease.get()).take() }) else {
        slot.state.store(C_LEASE_ACTIVE, Ordering::Release);
        return Err(Error::Internal(
            "active C memory lease has no payload".into(),
        ));
    };
    let owner = slot.owner;
    if let Err(error) = payload.close_before_release(|| {
        // Publish foreign-handle capacity while the underlying ledger is
        // still locked and its record remains unavailable. No access to this
        // slot is allowed after the closure returns because another acquire
        // may immediately reuse it.
        slot.state.store(C_LEASE_EMPTY, Ordering::Release);
        #[cfg(test)]
        run_c_lease_close_test_hook(std::ptr::from_ref(slot));
    }) {
        unsafe { *slot.lease.get() = Some(payload) };
        slot.state.store(C_LEASE_ACTIVE, Ordering::Release);
        return Err(error);
    }
    drop(payload);
    // No slot access is allowed after this decrement: it can destroy the
    // self-owning table when the admission handle was already released.
    unsafe { Arc::decrement_strong_count(owner) };
    Ok(())
}

unsafe fn initialize_admission_outputs(status: *mut u32, output: *mut *mut CMemoryLease) {
    if let Some(status) = status.as_mut() {
        *status = 0;
    }
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_admission_create_v1(
    options: *const CMemoryAdmissionOptionsV1,
    output: *mut *mut CMemoryAdmission,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(options, output.cast_const())
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output memory admission pointer is null".into(),
            ));
        }
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory admission options are null".into()))?;
        validate_v1_header(
            options.abi_size,
            std::mem::size_of::<CMemoryAdmissionOptionsV1>(),
            options.flags,
            "memory_admission_options_v1",
        )?;
        validate_zero_reserved(&options.reserved, "memory_admission_options_v1")?;
        let capacity = usize::try_from(options.capacity_bytes).map_err(|_| {
            Error::ResourceLimit("memory admission capacity does not fit size_t".into())
        })?;
        let records = usize::try_from(options.record_capacity).map_err(|_| {
            Error::ResourceLimit("memory admission record capacity does not fit size_t".into())
        })?;
        let admission = MemoryAdmission::try_new(capacity, records)?;
        *output = Box::into_raw(try_box(CMemoryAdmission {
            owner: c_admission_owner(admission, records)?,
        })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_admission_get_info_v1(
    admission: *const CMemoryAdmission,
    output: *mut CMemoryAdmissionInfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(admission, output.cast_const())
        || ffi_error_aliases(error, admission)
        || ffi_error_aliases(error, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let value = output
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory admission info is null".into()))?;
        validate_v1_header(
            value.abi_size,
            std::mem::size_of::<CMemoryAdmissionInfoV1>(),
            value.flags,
            "memory_admission_info_v1",
        )?;
        if value.reserved0 != 0 {
            return Err(Error::InvalidArgument(
                "memory_admission_info_v1.reserved0 must be zero".into(),
            ));
        }
        validate_zero_reserved(&value.reserved, "memory_admission_info_v1")?;
        let info = admission_ref(admission)?.owner.admission.info()?;
        *output = CMemoryAdmissionInfoV1 {
            abi_size: std::mem::size_of::<CMemoryAdmissionInfoV1>() as u32,
            flags: 0,
            capacity_bytes: info.capacity_bytes as u64,
            record_capacity: info.record_capacity as u64,
            requested_bytes: info.requested_bytes,
            current_bytes: info.current_bytes as u64,
            peak_bytes: info.peak_bytes as u64,
            requests: info.requests,
            acquired: info.acquired,
            would_block: info.would_block,
            tracker_failures: info.tracker_failures,
            live_leases: info.live_leases as u64,
            requested_byte_accounting_is_exact: 1,
            reserved0: 0,
            reserved: [0; 4],
        };
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_admission_close_v1(
    admission: *mut *mut CMemoryAdmission,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        admission,
        error,
        "memory admission owner slot is null",
        release_boxed,
    )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_admission_try_v1(
    admission: *const CMemoryAdmission,
    bytes: usize,
    alignment_bytes: usize,
    status: *mut u32,
    output: *mut *mut CMemoryLease,
    error: *mut CError,
) -> u32 {
    let controls_alias = ffi_control_alias(admission, status.cast_const())
        || ffi_control_alias(admission, output.cast_const())
        || ffi_control_alias(status.cast_const(), output.cast_const());
    let error_alias = ffi_error_aliases(error, admission)
        || ffi_error_aliases(error, status.cast_const())
        || ffi_error_aliases(error, output.cast_const());
    if controls_alias || error_alias {
        return Code::InvalidArgument as u32;
    }
    initialize_admission_outputs(status, output);
    call(error, || {
        if status.is_null() || output.is_null() {
            return Err(Error::InvalidArgument(
                "memory admission status and lease outputs must be non-null".into(),
            ));
        }
        let admission = admission_ref(admission)?;
        try_write_lease(&admission.owner, bytes, alignment_bytes, status, output)
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_admission_release(admission: *mut CMemoryAdmission) {
    release_boxed(admission);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_lease_get_info_v1(
    lease: *const CMemoryLease,
    output: *mut CMemoryLeaseInfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(lease, output.cast_const())
        || ffi_error_aliases(error, lease)
        || ffi_error_aliases(error, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let value = output
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory lease info is null".into()))?;
        validate_v1_header(
            value.abi_size,
            std::mem::size_of::<CMemoryLeaseInfoV1>(),
            value.flags,
            "memory_lease_info_v1",
        )?;
        validate_zero_reserved(&value.reserved, "memory_lease_info_v1")?;
        let (bytes, alignment) = c_lease_info(lease)?;
        *output = CMemoryLeaseInfoV1 {
            abi_size: std::mem::size_of::<CMemoryLeaseInfoV1>() as u32,
            flags: 0,
            bytes: bytes as u64,
            alignment_bytes: alignment as u64,
            reserved: [0; 4],
        };
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_lease_close_v1(
    lease: *mut *mut CMemoryLease,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(lease, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = lease
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("memory lease slot is null".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        close_c_lease(*slot)?;
        *slot = ptr::null_mut();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_lease_release(lease: *mut CMemoryLease) {
    if !lease.is_null() && close_c_lease(lease).is_err() {
        std::process::abort();
    }
}
