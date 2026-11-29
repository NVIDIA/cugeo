// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned C ABI for the caller-owned CUDA temporal-compositing session.
//!
//! This module is intentionally independent from the host FFI descriptors:
//! every pointer below is an opaque CUDA address (`uintptr_t` in C), scalar
//! device rasters carry their own positive strides, and all lifetimes extend
//! through stream completion.  The symbols remain present without the `cuda`
//! feature and report `CUGEO_RASTER_CUDA_UNAVAILABLE`.

#[cfg(feature = "cuda")]
use crate::composite_cuda::{
    CompositePrepared as NativePrepared, CudaCandidate as NativeCandidate,
    CudaOutput as NativeOutput, CudaSession as NativeSession,
    CudaSessionState as NativeSessionState, Execution as NativeExecution,
};
use crate::ffi::{contain_panic, CCompositeComputeReceiptV2};
#[cfg(feature = "cuda")]
use crate::ffi::{
    write_composite_compute_receipt_v2, COMPOSITE_COMPUTE_PHASE_EXECUTION,
    COMPOSITE_COMPUTE_PHASE_SESSION,
};
#[cfg(feature = "cuda")]
use crate::CompositeTile;
#[cfg(feature = "cuda")]
use crate::Provenance;
use crate::{CompositePlan, Error, Result};
use std::ffi::c_char;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::ptr;
#[cfg(feature = "cuda")]
use std::sync::Arc;

const ERROR_CAPACITY: usize = 512;

#[repr(u32)]
enum Code {
    Success = 0,
    InvalidArgument = 1,
    Unsupported = 2,
    Buffer = 3,
    Io = 4,
    CudaUnavailable = 5,
    Cuda = 6,
    WouldBlock = 7,
    ResourceLimit = 8,
    Internal = 255,
}

/// ABI-compatible with `cugeo_raster_error` from `cugeo/raster/raster.h`.
#[repr(C)]
pub struct CCompositeCudaError {
    pub abi_size: u32,
    pub code: u32,
    pub message: [c_char; ERROR_CAPACITY],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCompositeCudaTileV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub reserved: [u64; 4],
}

/// Exact caller-allocation requirements for one prepared tile.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCompositeCudaLayoutV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub state_bytes: usize,
    pub state_alignment: usize,
    pub scratch_bytes: usize,
    pub scratch_alignment: usize,
    pub reserved: [u64; 4],
}

/// Begin one context-bound, stream-bound session.
///
/// State and scratch are writable device memory. Scratch is the exact
/// status-validation allocation returned by the layout query. The state,
/// scratch, stream, and allocation owners remain caller-owned through session
/// drain or execution completion.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCompositeCudaBeginV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub tile: CCompositeCudaTileV1,
    pub state: usize,
    pub state_bytes: usize,
    pub scratch: usize,
    pub scratch_bytes: usize,
    pub stream: usize,
    pub reserved: [u64; 4],
}

/// One already-aligned candidate in CUDA-device-accessible memory.
///
/// Values use the plan's candidate dtype and band count. Validity is an
/// optional packed LSB-first bitmap and status is an optional packed byte
/// raster. Key, score, and metric are binary64 scalar rasters; QA class is a
/// uint32 scalar raster. Optional null pointers require zero extent/strides.
/// Producer work must be ordered before accumulation and all described bytes
/// must remain unchanged until the session stream consumes the submission.
///
/// `replay_digest` is a caller attestation, not a library-computed or
/// cryptographic digest. Multipass callers must set `has_replay_digest` and
/// recompute all four words after producer completion for every submission
/// from exact bit patterns of logical values/key/QA/quality-or-score/metric/
/// validity/status content and dtype/dimensions/bands/presence/positive-stride
/// layout. Attested storage remains immutable until consumed. Stale or forged
/// values violate the contract and cannot be detected independently.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCompositeCudaCandidateV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub values: usize,
    pub values_bytes: usize,
    pub value_row_stride_bytes: usize,
    pub value_pixel_stride_bytes: usize,
    pub value_band_stride_bytes: usize,
    pub validity: usize,
    pub validity_bytes: usize,
    pub status: usize,
    pub status_bytes: usize,
    pub key: usize,
    pub key_bytes: usize,
    pub key_row_stride_bytes: usize,
    pub key_pixel_stride_bytes: usize,
    pub qa_class: usize,
    pub qa_class_bytes: usize,
    pub qa_row_stride_bytes: usize,
    pub qa_pixel_stride_bytes: usize,
    pub score: usize,
    pub score_bytes: usize,
    pub score_row_stride_bytes: usize,
    pub score_pixel_stride_bytes: usize,
    pub metric: usize,
    pub metric_bytes: usize,
    pub metric_row_stride_bytes: usize,
    pub metric_pixel_stride_bytes: usize,
    pub scene_id: u64,
    pub timestamp: i64,
    pub scene_ordinal: u64,
    pub has_replay_digest: u32,
    pub reserved0: u32,
    pub replay_digest: [u64; 4],
    pub reserved: [u64; 4],
}

/// Caller-owned CUDA outputs for one finalized tile.
///
/// The destination dtype is determined by the reducer output precision.
/// Validity, status, and uint64 count are required. Optional products must
/// exactly match the plan. ABI-v1 uncertainty is packed pixel-interleaved
/// binary64; its explicit strides make that restriction independently
/// checkable before submission.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCompositeCudaOutputV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub destination: usize,
    pub destination_bytes: usize,
    pub destination_row_stride_bytes: usize,
    pub destination_pixel_stride_bytes: usize,
    pub destination_band_stride_bytes: usize,
    pub validity: usize,
    pub validity_bytes: usize,
    pub status: usize,
    pub status_bytes: usize,
    pub count: usize,
    pub count_bytes: usize,
    pub scene_id: usize,
    pub scene_id_bytes: usize,
    pub timestamp: usize,
    pub timestamp_bytes: usize,
    pub scene_ordinal: usize,
    pub scene_ordinal_bytes: usize,
    pub selected_key: usize,
    pub selected_key_bytes: usize,
    pub uncertainty: usize,
    pub uncertainty_bytes: usize,
    pub uncertainty_row_stride_bytes: usize,
    pub uncertainty_pixel_stride_bytes: usize,
    pub uncertainty_band_stride_bytes: usize,
    pub reserved: [u64; 4],
}

/// Host-visible lifecycle and replay counters. No device synchronization is
/// performed to populate this descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CCompositeCudaStatusV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub lifecycle: u32,
    pub reserved0: u32,
    pub current_pass: usize,
    pub required_passes: usize,
    pub accumulated_candidates: usize,
    pub completed_passes: usize,
    pub candidate_submissions: u64,
    pub reserved: [u64; 3],
}

#[cfg(target_pointer_width = "64")]
const _: [(); 520] = [(); std::mem::size_of::<CCompositeCudaError>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 72] = [(); std::mem::size_of::<CCompositeCudaTileV1>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 72] = [(); std::mem::size_of::<CCompositeCudaLayoutV1>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 152] = [(); std::mem::size_of::<CCompositeCudaBeginV1>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 304] = [(); std::mem::size_of::<CCompositeCudaCandidateV1>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 232] = [(); std::mem::size_of::<CCompositeCudaOutputV1>()];
#[cfg(target_pointer_width = "64")]
const _: [(); 80] = [(); std::mem::size_of::<CCompositeCudaStatusV1>()];

#[cfg(feature = "cuda")]
pub struct CCompositePrepared {
    inner: NativePrepared,
}

#[cfg(not(feature = "cuda"))]
pub struct CCompositePrepared;

#[cfg(feature = "cuda")]
pub struct CCompositeCudaSession {
    inner: NativeSession,
    bands: usize,
}

#[cfg(not(feature = "cuda"))]
pub struct CCompositeCudaSession;

#[cfg(feature = "cuda")]
pub struct CCompositeExecution {
    inner: NativeExecution,
}

#[cfg(not(feature = "cuda"))]
pub struct CCompositeExecution;

fn error_code(error: &Error) -> Code {
    match error {
        Error::WouldBlock => Code::WouldBlock,
        Error::InvalidArgument(_) => Code::InvalidArgument,
        Error::Unsupported(_) | Error::Jpeg2000Rejected { .. } => Code::Unsupported,
        Error::Buffer(_) => Code::Buffer,
        Error::ResourceLimit(_) => Code::ResourceLimit,
        Error::Io(_) => Code::Io,
        Error::CudaUnavailable(_) => Code::CudaUnavailable,
        Error::Cuda(_) => Code::Cuda,
        Error::Internal(_) => Code::Internal,
    }
}

unsafe fn clear_error(output: *mut CCompositeCudaError) {
    if let Some(output) = output.as_mut() {
        output.code = 0;
        output.message = [0; ERROR_CAPACITY];
    }
}

fn error_aliases<T>(error: *const CCompositeCudaError, value: *const T) -> bool {
    if error.is_null() || value.is_null() {
        return false;
    }
    let error_start = error as usize;
    let value_start = value as usize;
    let Some(error_end) = error_start.checked_add(std::mem::size_of::<CCompositeCudaError>())
    else {
        return true;
    };
    let Some(value_end) = value_start.checked_add(std::mem::size_of::<T>()) else {
        return true;
    };
    error_start < value_end && value_start < error_end
}

unsafe fn write_error(output: *mut CCompositeCudaError, error: &Error) -> u32 {
    let code = error_code(error) as u32;
    if let Some(output) = output.as_mut() {
        output.code = code;
        output.message = [0; ERROR_CAPACITY];
        let message = error.to_string();
        let bytes = message.as_bytes();
        let length = bytes.len().min(ERROR_CAPACITY - 1);
        ptr::copy_nonoverlapping(bytes.as_ptr(), output.message.as_mut_ptr().cast(), length);
    }
    code
}

fn call(error: *mut CCompositeCudaError, function: impl FnOnce() -> Result<()>) -> u32 {
    unsafe { clear_error(error) };
    match contain_panic(function) {
        Some(Ok(())) => Code::Success as u32,
        Some(Err(value)) => unsafe { write_error(error, &value) },
        None => unsafe {
            write_error(
                error,
                &Error::Internal("panic contained at the CUDA composite C boundary".into()),
            )
        },
    }
}

unsafe fn initialize_string_output(buffer: *mut c_char, capacity: usize, required: *mut usize) {
    if let Some(required) = required.as_mut() {
        *required = 0;
    }
    if capacity != 0 && !buffer.is_null() {
        *buffer = 0;
    }
}

#[cfg(feature = "cuda")]
unsafe fn write_string(
    value: &str,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    let needed = value
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::Buffer("composite receipt string size overflows size_t".into()))?;
    let required = required
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("required string size pointer is null".into()))?;
    *required = needed;
    if capacity == 0 {
        if !buffer.is_null() {
            return Err(Error::InvalidArgument(
                "zero string capacity requires a null buffer".into(),
            ));
        }
        return Ok(());
    }
    if buffer.is_null() {
        return Err(Error::InvalidArgument(
            "nonzero string capacity requires a buffer".into(),
        ));
    }
    if capacity < needed {
        return Err(Error::Buffer(format!(
            "composite receipt buffer needs {needed} bytes but capacity is {capacity}"
        )));
    }
    ptr::copy_nonoverlapping(value.as_ptr(), buffer.cast(), value.len());
    *buffer.add(value.len()) = 0;
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn unavailable() -> Error {
    Error::CudaUnavailable("library was built without the cuda feature".into())
}

fn validate_header(actual: u32, expected: usize, flags: u32, name: &str) -> Result<()> {
    if actual as usize != expected {
        return Err(Error::InvalidArgument(format!(
            "{name}.abi_size is {actual}, expected {expected}"
        )));
    }
    if flags != 0 {
        return Err(Error::InvalidArgument(format!(
            "{name} flags contain unknown bits: 0x{flags:08x}"
        )));
    }
    Ok(())
}

fn validate_reserved(reserved: &[u64], name: &str) -> Result<()> {
    if reserved.iter().any(|value| *value != 0) {
        Err(Error::InvalidArgument(format!(
            "{name} reserved fields must be zero"
        )))
    } else {
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn tile_from_descriptor(tile: &CCompositeCudaTileV1) -> Result<CompositeTile> {
    validate_header(
        tile.abi_size,
        std::mem::size_of::<CCompositeCudaTileV1>(),
        tile.flags,
        "composite_cuda_tile",
    )?;
    validate_reserved(&tile.reserved, "composite_cuda_tile")?;
    Ok(CompositeTile::new(tile.x, tile.y, tile.width, tile.height))
}

#[cfg(feature = "cuda")]
unsafe fn plan_ref<'a>(plan: *const CompositePlan) -> Result<&'a CompositePlan> {
    plan.as_ref()
        .ok_or_else(|| Error::InvalidArgument("composite plan is null".into()))
}

#[cfg(feature = "cuda")]
unsafe fn prepared_ref<'a>(prepared: *const CCompositePrepared) -> Result<&'a CCompositePrepared> {
    prepared
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("prepared composite is null".into()))
}

#[cfg(feature = "cuda")]
unsafe fn session_mut<'a>(
    session: *mut CCompositeCudaSession,
) -> Result<&'a mut CCompositeCudaSession> {
    session
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("composite CUDA session is null".into()))
}

#[cfg(feature = "cuda")]
unsafe fn execution_mut<'a>(
    execution: *mut CCompositeExecution,
) -> Result<&'a mut CCompositeExecution> {
    execution
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("composite execution is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_prepare_cuda(
    plan: *const CompositePlan,
    cuda_context: usize,
    output: *mut *mut CCompositePrepared,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output prepared-composite pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (plan, cuda_context);
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let native = NativePrepared::new(Arc::new(plan_ref(plan)?.clone()), cuda_context)?;
            *output = Box::into_raw(Box::new(CCompositePrepared { inner: native }));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_prepared_release(
    prepared: *mut CCompositePrepared,
) {
    if !prepared.is_null() {
        drop(Box::from_raw(prepared));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_composite_prepared_close_v1(
    prepared: *mut *mut CCompositePrepared,
    error: *mut CCompositeCudaError,
) -> u32 {
    if error_aliases(error, prepared.cast_const()) {
        return Code::InvalidArgument as u32;
    }
    let object = if prepared.is_null() {
        ptr::null()
    } else {
        (*prepared).cast_const()
    };
    if error_aliases(error, object) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = prepared.as_mut().ok_or_else(|| {
            Error::InvalidArgument("composite prepared owner slot is null".into())
        })?;
        if !slot.is_null() {
            drop(Box::from_raw(*slot));
            *slot = ptr::null_mut();
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_state_layout(
    prepared: *const CCompositePrepared,
    tile: *const CCompositeCudaTileV1,
    output: *mut CCompositeCudaLayoutV1,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("CUDA layout output is null".into()))?;
        validate_header(
            output.abi_size,
            std::mem::size_of::<CCompositeCudaLayoutV1>(),
            output.flags,
            "composite_cuda_layout",
        )?;
        validate_reserved(&output.reserved, "composite_cuda_layout")?;
        output.state_bytes = 0;
        output.state_alignment = 0;
        output.scratch_bytes = 0;
        output.scratch_alignment = 0;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, tile);
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let tile = tile
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("composite CUDA tile is null".into()))?;
            let prepared = prepared_ref(prepared)?;
            let tile = tile_from_descriptor(tile)?;
            let layout = prepared.inner.state_layout(tile)?;
            let scratch = prepared.inner.scratch_layout(tile)?;
            output.state_bytes = layout.bytes;
            output.state_alignment = layout.alignment;
            output.scratch_bytes = scratch.bytes;
            output.scratch_alignment = scratch.alignment;
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_begin(
    prepared: *const CCompositePrepared,
    descriptor: *const CCompositeCudaBeginV1,
    output: *mut *mut CCompositeCudaSession,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output composite CUDA session pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, descriptor);
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let descriptor = descriptor.as_ref().ok_or_else(|| {
                Error::InvalidArgument("composite CUDA begin descriptor is null".into())
            })?;
            validate_header(
                descriptor.abi_size,
                std::mem::size_of::<CCompositeCudaBeginV1>(),
                descriptor.flags,
                "composite_cuda_begin",
            )?;
            validate_reserved(&descriptor.reserved, "composite_cuda_begin")?;
            let tile = tile_from_descriptor(&descriptor.tile)?;
            let prepared = prepared_ref(prepared)?;
            let bands = prepared.inner.plan().candidate().bands;
            let native = prepared.inner.begin_with_scratch(
                tile,
                descriptor.state as *mut c_void,
                descriptor.state_bytes,
                descriptor.scratch as *mut c_void,
                descriptor.scratch_bytes,
                descriptor.stream,
            )?;
            *output = Box::into_raw(Box::new(CCompositeCudaSession {
                inner: native,
                bands,
            }));
            Ok(())
        }
    })
}

#[cfg(feature = "cuda")]
fn candidate_from_descriptor(descriptor: &CCompositeCudaCandidateV1) -> Result<NativeCandidate> {
    validate_header(
        descriptor.abi_size,
        std::mem::size_of::<CCompositeCudaCandidateV1>(),
        descriptor.flags,
        "composite_cuda_candidate",
    )?;
    validate_reserved(&descriptor.reserved, "composite_cuda_candidate")?;
    if descriptor.has_replay_digest > 1 {
        return Err(Error::InvalidArgument(
            "composite_cuda_candidate.has_replay_digest must be zero or one".into(),
        ));
    }
    if descriptor.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "composite_cuda_candidate.reserved0 must be zero".into(),
        ));
    }
    // SAFETY: this only constructs an opaque device descriptor. The native
    // session validates every address/extent/stride before submission; C owns
    // device accessibility, producer ordering, and lifetime through drain.
    let mut candidate = unsafe {
        NativeCandidate::from_raw(
            descriptor.values as *const c_void,
            descriptor.values_bytes,
            descriptor.value_row_stride_bytes,
            descriptor.value_pixel_stride_bytes,
            descriptor.value_band_stride_bytes,
            Provenance::new(
                descriptor.scene_id,
                descriptor.timestamp,
                descriptor.scene_ordinal,
            ),
        )
    };
    candidate.validity = descriptor.validity as *const u8;
    candidate.validity_extent = descriptor.validity_bytes;
    candidate.status = descriptor.status as *const u8;
    candidate.status_extent = descriptor.status_bytes;
    candidate.key = descriptor.key as *const f64;
    candidate.key_extent = descriptor.key_bytes;
    candidate.key_row_stride = descriptor.key_row_stride_bytes;
    candidate.key_pixel_stride = descriptor.key_pixel_stride_bytes;
    candidate.qa_class = descriptor.qa_class as *const u32;
    candidate.qa_class_extent = descriptor.qa_class_bytes;
    candidate.qa_row_stride = descriptor.qa_row_stride_bytes;
    candidate.qa_pixel_stride = descriptor.qa_pixel_stride_bytes;
    candidate.score = descriptor.score as *const f64;
    candidate.score_extent = descriptor.score_bytes;
    candidate.score_row_stride = descriptor.score_row_stride_bytes;
    candidate.score_pixel_stride = descriptor.score_pixel_stride_bytes;
    candidate.metric = descriptor.metric as *const f64;
    candidate.metric_extent = descriptor.metric_bytes;
    candidate.metric_row_stride = descriptor.metric_row_stride_bytes;
    candidate.metric_pixel_stride = descriptor.metric_pixel_stride_bytes;
    candidate.replay_digest =
        (descriptor.has_replay_digest != 0).then_some(descriptor.replay_digest);
    Ok(candidate)
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_session_accumulate(
    session: *mut CCompositeCudaSession,
    descriptor: *const CCompositeCudaCandidateV1,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (session, descriptor);
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let descriptor = descriptor
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("composite CUDA candidate is null".into()))?;
            let candidate = candidate_from_descriptor(descriptor)?;
            session_mut(session)?.inner.accumulate(&candidate)
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_next_pass(
    session: *mut CCompositeCudaSession,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = session;
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        session_mut(session)?.inner.next_pass()
    })
}

#[cfg(feature = "cuda")]
fn output_from_descriptor(
    session: &CCompositeCudaSession,
    descriptor: &CCompositeCudaOutputV1,
) -> Result<NativeOutput> {
    validate_header(
        descriptor.abi_size,
        std::mem::size_of::<CCompositeCudaOutputV1>(),
        descriptor.flags,
        "composite_cuda_output",
    )?;
    validate_reserved(&descriptor.reserved, "composite_cuda_output")?;
    if descriptor.uncertainty == 0 {
        if descriptor.uncertainty_bytes != 0
            || descriptor.uncertainty_row_stride_bytes != 0
            || descriptor.uncertainty_pixel_stride_bytes != 0
            || descriptor.uncertainty_band_stride_bytes != 0
        {
            return Err(Error::Buffer(
                "null CUDA uncertainty output must have zero extent and strides".into(),
            ));
        }
    } else {
        let tile = session.inner.tile();
        let bands = session.bands;
        let pixel_stride = bands
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| Error::Buffer("uncertainty pixel stride overflows size_t".into()))?;
        let row_stride = tile
            .width
            .checked_mul(pixel_stride)
            .ok_or_else(|| Error::Buffer("uncertainty row stride overflows size_t".into()))?;
        crate::raster::validate_element_layout(
            descriptor.uncertainty as usize,
            descriptor.uncertainty_bytes,
            tile.width,
            tile.height,
            bands,
            descriptor.uncertainty_row_stride_bytes,
            descriptor.uncertainty_pixel_stride_bytes,
            descriptor.uncertainty_band_stride_bytes,
            std::mem::size_of::<f64>(),
        )?;
        if (bands > 1 && descriptor.uncertainty_band_stride_bytes != std::mem::size_of::<f64>())
            || descriptor.uncertainty_pixel_stride_bytes != pixel_stride
            || descriptor.uncertainty_row_stride_bytes != row_stride
        {
            return Err(Error::Unsupported(
                "CUDA uncertainty output must be packed pixel-interleaved binary64 in ABI v1"
                    .into(),
            ));
        }
    }
    Ok(NativeOutput {
        values: descriptor.destination as *mut c_void,
        values_extent: descriptor.destination_bytes,
        value_row_stride: descriptor.destination_row_stride_bytes,
        value_pixel_stride: descriptor.destination_pixel_stride_bytes,
        value_band_stride: descriptor.destination_band_stride_bytes,
        validity: descriptor.validity as *mut u8,
        validity_extent: descriptor.validity_bytes,
        status: descriptor.status as *mut u8,
        status_extent: descriptor.status_bytes,
        count: descriptor.count as *mut u64,
        count_extent: descriptor.count_bytes,
        scene_id: descriptor.scene_id as *mut u64,
        scene_id_extent: descriptor.scene_id_bytes,
        timestamp: descriptor.timestamp as *mut i64,
        timestamp_extent: descriptor.timestamp_bytes,
        scene_ordinal: descriptor.scene_ordinal as *mut u64,
        scene_ordinal_extent: descriptor.scene_ordinal_bytes,
        selected_key: descriptor.selected_key as *mut f64,
        selected_key_extent: descriptor.selected_key_bytes,
        uncertainty: descriptor.uncertainty as *mut f64,
        uncertainty_extent: descriptor.uncertainty_bytes,
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_session_finalize(
    session: *mut CCompositeCudaSession,
    descriptor: *const CCompositeCudaOutputV1,
    output: *mut *mut CCompositeExecution,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output composite execution pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (session, descriptor);
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let session = session_mut(session)?;
            let descriptor = descriptor
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("composite CUDA output is null".into()))?;
            let native_output = output_from_descriptor(session, descriptor)?;
            let execution = session.inner.finalize(&native_output)?;
            *output = Box::into_raw(Box::new(CCompositeExecution { inner: execution }));
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_session_status(
    session: *const CCompositeCudaSession,
    output: *mut CCompositeCudaStatusV1,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("CUDA session status output is null".into()))?;
        validate_header(
            output.abi_size,
            std::mem::size_of::<CCompositeCudaStatusV1>(),
            output.flags,
            "composite_cuda_status",
        )?;
        validate_reserved(&output.reserved, "composite_cuda_status")?;
        output.lifecycle = 0;
        output.reserved0 = 0;
        output.current_pass = 0;
        output.required_passes = 0;
        output.accumulated_candidates = 0;
        output.completed_passes = 0;
        output.candidate_submissions = 0;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = session;
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let session = session
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("CUDA session is null".into()))?;
            output.lifecycle = match session.inner.state() {
                NativeSessionState::Accumulating => 1,
                NativeSessionState::Finalized => 2,
                NativeSessionState::Cancelled => 3,
                NativeSessionState::Failed => 4,
                NativeSessionState::Released => 5,
            };
            output.current_pass = session.inner.current_pass();
            output.required_passes = session.inner.required_passes();
            output.accumulated_candidates = session.inner.accumulated_candidates();
            output.completed_passes = session.inner.completed_passes();
            output.candidate_submissions = session.inner.candidate_submissions();
            Ok(())
        }
    })
}

/// Additive schema-v2 receipt populated from host-side dispatch/accounting
/// state without synchronizing the CUDA stream.
#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_session_receipt_v2(
    session: *const CCompositeCudaSession,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CCompositeCudaError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = session;
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let session = session
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("CUDA session is null".into()))?;
            write_string(
                &session.inner.dispatch_receipt().explain_json(),
                buffer,
                capacity,
                required,
            )
        }
    })
}

/// Authoritative typed schema-v2 session receipt. This reads host-side
/// accounting only and never synchronizes the CUDA stream.
#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_session_compute_receipt_v2(
    session: *const CCompositeCudaSession,
    receipt: *mut CCompositeComputeReceiptV2,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (session, receipt);
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let session = session
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("CUDA session is null".into()))?;
            write_composite_compute_receipt_v2(
                receipt,
                &session.inner.dispatch_receipt(),
                COMPOSITE_COMPUTE_PHASE_SESSION,
            )
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_cancel(
    session: *mut CCompositeCudaSession,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = session;
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        session_mut(session)?.inner.cancel()
    })
}

/// Release drains active/failed work on the session stream. If it reports an
/// error the handle remains valid and may be released again.
#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_session_release(
    session: *mut CCompositeCudaSession,
    error: *mut CCompositeCudaError,
) -> u32 {
    if session.is_null() {
        clear_error(error);
        return Code::Success as u32;
    }
    let result = call(error, || {
        #[cfg(not(feature = "cuda"))]
        return Err(unavailable());
        #[cfg(feature = "cuda")]
        (*session).inner.release()
    });
    if result == Code::Success as u32 {
        drop(Box::from_raw(session));
    }
    result
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_cuda_session_close_v1(
    session: *mut *mut CCompositeCudaSession,
    error: *mut CCompositeCudaError,
) -> u32 {
    if error_aliases(error, session.cast_const()) {
        return Code::InvalidArgument as u32;
    }
    let object = if session.is_null() {
        ptr::null()
    } else {
        (*session).cast_const()
    };
    if error_aliases(error, object) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = session
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("composite session owner slot is null".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "cuda"))]
        return Err(unavailable());
        #[cfg(feature = "cuda")]
        {
            (**slot).inner.release()?;
            drop(Box::from_raw(*slot));
            *slot = ptr::null_mut();
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_execution_query(
    execution: *mut CCompositeExecution,
    complete: *mut i32,
    error: *mut CCompositeCudaError,
) -> u32 {
    if let Some(complete) = complete.as_mut() {
        *complete = 0;
    }
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete pointer is null".into()));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            *complete = i32::from(execution_mut(execution)?.inner.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_execution_wait(
    execution: *mut CCompositeExecution,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        execution_mut(execution)?.inner.wait()
    })
}

/// Additive schema-v2 execution receipt. Query or wait first when completed
/// timing is required; this function itself never synchronizes.
#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_execution_receipt_v2(
    execution: *const CCompositeExecution,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CCompositeCudaError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let execution = execution
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("composite execution is null".into()))?;
            write_string(
                &execution.inner.dispatch_receipt().explain_json(),
                buffer,
                capacity,
                required,
            )
        }
    })
}

/// Authoritative typed schema-v2 execution receipt. Query or wait first when
/// completion timing is required; this function itself never synchronizes.
#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_execution_compute_receipt_v2(
    execution: *const CCompositeExecution,
    receipt: *mut CCompositeComputeReceiptV2,
    error: *mut CCompositeCudaError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (execution, receipt);
            return Err(unavailable());
        }
        #[cfg(feature = "cuda")]
        {
            let execution = execution
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("composite execution is null".into()))?;
            write_composite_compute_receipt_v2(
                receipt,
                &execution.inner.dispatch_receipt(),
                COMPOSITE_COMPUTE_PHASE_EXECUTION,
            )
        }
    })
}

/// Waits for stream completion and destroys the event. If context validation
/// prevents waiting, the handle remains owned by the caller for a later retry.
#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_execution_release(
    execution: *mut CCompositeExecution,
    error: *mut CCompositeCudaError,
) -> u32 {
    if execution.is_null() {
        clear_error(error);
        return Code::Success as u32;
    }
    let result = call(error, || {
        #[cfg(not(feature = "cuda"))]
        return Err(unavailable());
        #[cfg(feature = "cuda")]
        (*execution).inner.release()
    });
    if result == Code::Success as u32 {
        drop(Box::from_raw(execution));
    }
    result
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_composite_execution_close_v1(
    execution: *mut *mut CCompositeExecution,
    error: *mut CCompositeCudaError,
) -> u32 {
    if error_aliases(error, execution.cast_const()) {
        return Code::InvalidArgument as u32;
    }
    let object = if execution.is_null() {
        ptr::null()
    } else {
        (*execution).cast_const()
    };
    if error_aliases(error, object) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = execution.as_mut().ok_or_else(|| {
            Error::InvalidArgument("composite execution owner slot is null".into())
        })?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "cuda"))]
        return Err(unavailable());
        #[cfg(feature = "cuda")]
        {
            (**slot).inner.release()?;
            drop(Box::from_raw(*slot));
            *slot = ptr::null_mut();
            Ok(())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error() -> CCompositeCudaError {
        CCompositeCudaError {
            abi_size: std::mem::size_of::<CCompositeCudaError>() as u32,
            code: 99,
            message: [1; ERROR_CAPACITY],
        }
    }

    #[test]
    fn cuda_descriptors_have_frozen_64_bit_sizes() {
        if cfg!(target_pointer_width = "64") {
            assert_eq!(std::mem::size_of::<CCompositeCudaError>(), 520);
            assert_eq!(std::mem::size_of::<CCompositeCudaTileV1>(), 72);
            assert_eq!(std::mem::size_of::<CCompositeCudaLayoutV1>(), 72);
            assert_eq!(std::mem::size_of::<CCompositeCudaBeginV1>(), 152);
            assert_eq!(std::mem::size_of::<CCompositeCudaCandidateV1>(), 304);
            assert_eq!(std::mem::size_of::<CCompositeCudaOutputV1>(), 232);
            assert_eq!(std::mem::size_of::<CCompositeCudaStatusV1>(), 80);
            assert_eq!(std::mem::size_of::<CCompositeComputeReceiptV2>(), 456);
        }
    }

    #[test]
    fn descriptor_validation_rejects_unknown_flags_and_reserved_fields() {
        assert!(validate_header(72, 72, 1, "layout").is_err());
        assert!(validate_header(71, 72, 0, "layout").is_err());
        assert!(validate_reserved(&[0, 0, 1, 0], "layout").is_err());
    }

    #[test]
    fn pointer_to_pointer_closes_validate_slots_and_are_idempotent() {
        let mut error = error();
        unsafe {
            assert_eq!(
                cugeo_raster_composite_prepared_close_v1(ptr::null_mut(), &mut error),
                Code::InvalidArgument as u32
            );
            assert_eq!(
                cugeo_raster_composite_cuda_session_close_v1(ptr::null_mut(), &mut error),
                Code::InvalidArgument as u32
            );
            assert_eq!(
                cugeo_raster_composite_execution_close_v1(ptr::null_mut(), &mut error),
                Code::InvalidArgument as u32
            );

            let mut prepared = ptr::null_mut();
            let mut session = ptr::null_mut();
            let mut execution = ptr::null_mut();
            assert_eq!(
                cugeo_raster_composite_prepared_close_v1(&mut prepared, &mut error),
                Code::Success as u32
            );
            assert_eq!(
                cugeo_raster_composite_cuda_session_close_v1(&mut session, &mut error),
                Code::Success as u32
            );
            assert_eq!(
                cugeo_raster_composite_execution_close_v1(&mut execution, &mut error),
                Code::Success as u32
            );

            let alias = (&raw mut error).cast::<*mut CCompositePrepared>();
            assert_eq!(
                cugeo_raster_composite_prepared_close_v1(alias, &mut error),
                Code::InvalidArgument as u32
            );
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn non_cuda_symbols_initialize_outputs_and_report_cuda_unavailable() {
        let mut prepared = 1usize as *mut CCompositePrepared;
        let mut error = error();
        assert_eq!(
            unsafe {
                cugeo_raster_composite_prepare_cuda(ptr::null(), 0, &mut prepared, &mut error)
            },
            Code::CudaUnavailable as u32
        );
        assert!(prepared.is_null());
        assert_eq!(error.code, Code::CudaUnavailable as u32);

        let mut layout = CCompositeCudaLayoutV1 {
            abi_size: std::mem::size_of::<CCompositeCudaLayoutV1>() as u32,
            flags: 0,
            state_bytes: usize::MAX,
            state_alignment: usize::MAX,
            scratch_bytes: usize::MAX,
            scratch_alignment: usize::MAX,
            reserved: [0; 4],
        };
        assert_eq!(
            unsafe {
                cugeo_raster_composite_cuda_state_layout(
                    ptr::null(),
                    ptr::null(),
                    &mut layout,
                    &mut error,
                )
            },
            Code::CudaUnavailable as u32
        );
        assert_eq!(layout.state_bytes, 0);
        assert_eq!(layout.state_alignment, 0);
        assert_eq!(layout.scratch_bytes, 0);
        assert_eq!(layout.scratch_alignment, 0);

        let mut complete = 7;
        assert_eq!(
            unsafe {
                cugeo_raster_composite_execution_query(ptr::null_mut(), &mut complete, &mut error)
            },
            Code::CudaUnavailable as u32
        );
        assert_eq!(complete, 0);

        let mut required = usize::MAX;
        let mut receipt = [1 as c_char; 4];
        assert_eq!(
            unsafe {
                cugeo_raster_composite_cuda_session_receipt_v2(
                    ptr::null(),
                    receipt.as_mut_ptr(),
                    receipt.len(),
                    &mut required,
                    &mut error,
                )
            },
            Code::CudaUnavailable as u32
        );
        assert_eq!(required, 0);
        assert_eq!(receipt[0], 0);
        required = usize::MAX;
        receipt[0] = 1;
        assert_eq!(
            unsafe {
                cugeo_raster_composite_execution_receipt_v2(
                    ptr::null(),
                    receipt.as_mut_ptr(),
                    receipt.len(),
                    &mut required,
                    &mut error,
                )
            },
            Code::CudaUnavailable as u32
        );
        assert_eq!(required, 0);
        assert_eq!(receipt[0], 0);

        // Typed receipt queries are atomic on failure. In particular, a
        // feature-off build reports unavailability without replacing the
        // caller's initialized record.
        let mut typed: CCompositeComputeReceiptV2 = unsafe { std::mem::zeroed() };
        typed.abi_size = std::mem::size_of::<CCompositeComputeReceiptV2>() as u32;
        typed.candidate_dtype = 99;
        let unchanged = typed;
        assert_eq!(
            unsafe {
                cugeo_raster_composite_cuda_session_compute_receipt_v2(
                    ptr::null(),
                    &mut typed,
                    &mut error,
                )
            },
            Code::CudaUnavailable as u32
        );
        assert_eq!(typed.candidate_dtype, unchanged.candidate_dtype);
        assert_eq!(typed.schema_version, unchanged.schema_version);
        assert_eq!(
            unsafe {
                cugeo_raster_composite_execution_compute_receipt_v2(
                    ptr::null(),
                    &mut typed,
                    &mut error,
                )
            },
            Code::CudaUnavailable as u32
        );
        assert_eq!(typed.candidate_dtype, unchanged.candidate_dtype);
    }
}

#[cfg(test)]
include!("../tests/abi/generated/src_composite_cuda_ffi.rs");
