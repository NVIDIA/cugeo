// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
use crate::memory::Residency;
use crate::{Error, Result};
#[cfg(feature = "cuda")]
use std::ffi::c_int;
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::ptr;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use super::native_resource::{
    cugeo_raster_memory_resource_allocate_impl, cugeo_raster_memory_resource_check_process_impl,
    cugeo_raster_memory_resource_close_impl, cugeo_raster_memory_resource_create_callbacks_impl,
    cugeo_raster_memory_resource_create_cuda_async_pool_impl,
    cugeo_raster_memory_resource_create_preallocated_impl, cugeo_raster_memory_resource_free_impl,
    cugeo_raster_memory_resource_get_info_impl, cugeo_raster_memory_resource_release_impl,
    NativeCallbacks, NativePreallocated,
};
#[cfg(feature = "rmm")]
use super::native_resource::{
    cugeo_raster_rmm_adapter_allocate_impl, cugeo_raster_rmm_adapter_create_impl,
    cugeo_raster_rmm_adapter_free_impl, cugeo_raster_rmm_adapter_info_impl,
    cugeo_raster_rmm_adapter_release_impl, cugeo_raster_rmm_adapter_retain_impl, NativeRmmInfo,
    NativeRmmOptions,
};
#[cfg(feature = "cuda")]
use super::native_resource::{NativeMemoryResourceStats, NativeOptions};
use super::{
    MemoryCallbacks, MemoryResourceInfo, MemoryResourceKind, MemoryResourceOptions,
    PreallocatedMemory,
};
#[cfg(feature = "rmm")]
use super::{RmmResourceInfo, RmmResourceOptions};

#[cfg(feature = "rmm")]
enum MemoryResourceBackend {
    Generic,
    #[cfg(feature = "rmm")]
    Rmm(*mut c_void),
}

struct MemoryResourceInner {
    native: *mut c_void,
    /// Context declared at creation; fixed for the resource's lifetime.
    #[cfg(feature = "cuda")]
    cuda_context: usize,
    #[cfg(feature = "rmm")]
    backend: MemoryResourceBackend,
}

// SAFETY: native state is protected by its own mutex and callbacks declare a
// thread-safe C/C++ contract.  Device addresses are never host-dereferenced.
unsafe impl Send for MemoryResourceInner {}
unsafe impl Sync for MemoryResourceInner {}

impl Drop for MemoryResourceInner {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        unsafe {
            cugeo_raster_memory_resource_release_impl(self.native);
        }
    }
}

/// Retained native resource owner.  Clones share the same hard capacity and
/// exact counter ledger.
#[derive(Clone)]
pub struct MemoryResource {
    inner: Arc<MemoryResourceInner>,
}

impl MemoryResource {
    /// Shares aggregate admission, including control-table replacement overlap.
    /// Internal codec pools may grow their records while retaining live payloads.
    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn cuda_async_pool_admitted(
        options: MemoryResourceOptions,
        budget: &super::NativeBudget,
    ) -> Result<Self> {
        let controls = Self::control_bytes(options.record_capacity)?;
        if unsafe { (budget.reserve)(budget.owner, controls) } == 0 {
            return Err(Error::ResourceLimit(
                "codec resource controls exceed capacity".into(),
            ));
        }
        let resource = match Self::cuda_async_pool(options) {
            Ok(resource) => resource,
            Err(error) => {
                unsafe { (budget.release)(budget.owner, controls) };
                return Err(error);
            }
        };
        let admitted = native_check(
            unsafe {
                super::native_resource::cugeo_raster_memory_resource_admit_impl(
                    resource.native_handle(),
                    budget,
                    controls,
                )
            },
            "admit codec resource controls",
        );
        if let Err(error) = admitted {
            unsafe { (budget.release)(budget.owner, controls) };
            return Err(error);
        }
        Ok(resource)
    }
    /// Known generic native resource/record-array and Rust-inner payload bytes.
    /// This does not initialize CUDA, construct a resource or allocate controls.
    /// Capacity follows the resource's nonzero record domain; checked size
    /// overflow is a resource error. Arc headers, C++ allocator bookkeeping,
    /// CUDA event/pool internals and backend-specific adapters are excluded,
    /// opaque costs, not zero or a total process-memory guarantee.
    #[cfg(feature = "cuda")]
    pub(crate) fn control_bytes(record_capacity: usize) -> Result<usize> {
        let mut native = 0;
        native_check(
            unsafe {
                super::native_resource::cugeo_raster_memory_resource_control_bytes_impl(
                    record_capacity,
                    &mut native,
                )
            },
            "query generic memory resource control payload",
        )?;
        native
            .checked_add(std::mem::size_of::<MemoryResourceInner>())
            .ok_or_else(|| Error::ResourceLimit("memory resource control payload overflows".into()))
    }

    /// Creates a private CUDA asynchronous pool in the exact current context
    /// and device. The caller retains that context through every resource user.
    pub fn cuda_async_pool(options: MemoryResourceOptions) -> Result<Self> {
        if options.kind != MemoryResourceKind::CudaAsyncPool {
            return Err(Error::InvalidArgument(
                "cuda_async_pool requires CUDA_ASYNC_POOL resource kind".into(),
            ));
        }
        options.validate()?;
        #[cfg(feature = "cuda")]
        {
            let native_options = NativeOptions::from(options);
            let mut native = ptr::null_mut();
            let status = unsafe {
                cugeo_raster_memory_resource_create_cuda_async_pool_impl(
                    &native_options,
                    &mut native,
                )
            };
            if status == 1801 {
                return Err(Error::Unsupported(
                    "CUDA async-pool memory resource is unavailable".into(),
                ));
            }
            native_check(status, "create CUDA async-pool memory resource")?;
            Self::from_native(native, options)
        }
        #[cfg(not(feature = "cuda"))]
        Err(Error::Unsupported(
            "CUDA memory resources require the cuda feature".into(),
        ))
    }

    /// Creates a retained resource over a caller allocation.
    ///
    /// # Safety
    ///
    /// The pointer must identify the declared CUDA memory residency, context,
    /// device, extent, and alignment. The caller orders backing readiness on
    /// each operation stream and completes pinned backing readiness before CPU
    /// access. The owner callbacks must be thread-safe,
    /// non-throwing, and keep the allocation alive until their balanced release.
    /// The exact declared context must also remain alive until all
    /// resource clones have been closed or dropped.
    pub unsafe fn preallocated(
        options: MemoryResourceOptions,
        memory: PreallocatedMemory,
    ) -> Result<Self> {
        if options.kind != MemoryResourceKind::Preallocated {
            return Err(Error::InvalidArgument(
                "preallocated requires PREALLOCATED resource kind".into(),
            ));
        }
        options.validate()?;
        validate_preallocated(options, memory)?;
        #[cfg(feature = "cuda")]
        {
            let native_options = NativeOptions::from(options);
            let native_memory = NativePreallocated {
                data: memory.data,
                extent_bytes: memory.extent_bytes,
                allocation_alignment: memory.allocation_alignment,
                owner: memory.owner,
                retain: memory.retain,
                release: memory.release,
            };
            let mut native = ptr::null_mut();
            native_check(
                unsafe {
                    cugeo_raster_memory_resource_create_preallocated_impl(
                        &native_options,
                        &native_memory,
                        &mut native,
                    )
                },
                "create preallocated memory resource",
            )?;
            Self::from_native(native, options)
        }
        #[cfg(not(feature = "cuda"))]
        Err(Error::Unsupported(
            "preallocated CUDA resources require the cuda feature".into(),
        ))
    }

    /// Creates a retained C/C++ callback resource.
    ///
    /// # Safety
    ///
    /// Every callback must implement the documented context/device/residency/
    /// alignment/stream contract, remain valid through the retained owner
    /// lifetime, be thread-safe, and never throw or unwind. The exact declared
    /// context must remain alive until all resource clones close.
    pub unsafe fn callbacks(
        options: MemoryResourceOptions,
        callbacks: MemoryCallbacks,
    ) -> Result<Self> {
        if options.kind != MemoryResourceKind::Callback {
            return Err(Error::InvalidArgument(
                "callbacks requires CALLBACK resource kind".into(),
            ));
        }
        options.validate()?;
        if callbacks.owner.is_null() {
            return Err(Error::InvalidArgument(
                "memory callback owner is null".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let native_options = NativeOptions::from(options);
            let native_callbacks = NativeCallbacks {
                owner: callbacks.owner,
                retain: callbacks.retain,
                release: callbacks.release,
                allocate: callbacks.allocate,
                free: callbacks.free,
            };
            let mut native = ptr::null_mut();
            native_check(
                unsafe {
                    cugeo_raster_memory_resource_create_callbacks_impl(
                        &native_options,
                        &native_callbacks,
                        &mut native,
                    )
                },
                "create callback memory resource",
            )?;
            Self::from_native(native, options)
        }
        #[cfg(not(feature = "cuda"))]
        Err(Error::Unsupported(
            "stream-ordered callback resources require the cuda feature".into(),
        ))
    }

    /// Creates a private RMM 26.8 pool behind the stable callback contract.
    /// No process-global RMM resource is read or installed. The exact logical
    /// cap remains `options.hard_capacity_bytes`; the finite RMM retained-pool
    /// maximum is twice that cap to provide bounded allocator slack.
    #[cfg(feature = "rmm")]
    pub fn rmm(options: MemoryResourceOptions, rmm: RmmResourceOptions) -> Result<Self> {
        if options.kind != MemoryResourceKind::Callback
            || options.residency != Residency::CudaDevice
        {
            return Err(Error::InvalidArgument(
                "RMM requires CALLBACK kind and CUDA_DEVICE residency".into(),
            ));
        }
        options.validate()?;
        if options.guaranteed_alignment > 256
            || rmm.initial_pool_size_bytes == 0
            || rmm.initial_pool_size_bytes > options.hard_capacity_bytes
            || rmm.initial_pool_size_bytes % 256 != 0
            || options.hard_capacity_bytes % 256 != 0
        {
            return Err(Error::InvalidArgument(
                "RMM alignment must be <= 256 bytes and the initial pool size and logical hard capacity must be nonzero 256-byte multiples with initial <= logical hard capacity".into(),
            ));
        }
        let native_options = NativeRmmOptions {
            cuda_context: options.cuda_context,
            device_ordinal: options.device_ordinal,
            reserved0: 0,
            initial_pool_size_bytes: rmm.initial_pool_size_bytes,
            maximum_pool_size_bytes: options.hard_capacity_bytes.checked_mul(2).ok_or_else(
                || {
                    Error::InvalidArgument(
                        "RMM physical pool maximum overflows size_t at twice the logical capacity"
                            .into(),
                    )
                },
            )?,
        };
        let mut owner = ptr::null_mut();
        rmm_native_check(
            unsafe { cugeo_raster_rmm_adapter_create_impl(&native_options, &mut owner) },
            "create RMM adapter",
        )?;
        if owner.is_null() {
            return Err(Error::Internal(
                "RMM adapter creation returned a null owner".into(),
            ));
        }
        let callbacks = MemoryCallbacks {
            owner,
            retain: cugeo_raster_rmm_adapter_retain_impl,
            release: cugeo_raster_rmm_adapter_release_impl,
            allocate: cugeo_raster_rmm_adapter_allocate_impl,
            free: cugeo_raster_rmm_adapter_free_impl,
        };
        let created = unsafe { Self::callbacks(options, callbacks) };
        unsafe { cugeo_raster_rmm_adapter_release_impl(owner) };
        let mut resource = created?;
        Arc::get_mut(&mut resource.inner)
            .expect("new RMM resource has one Rust owner")
            .backend = MemoryResourceBackend::Rmm(owner);
        Ok(resource)
    }

    #[cfg(feature = "cuda")]
    fn from_native(native: *mut c_void, options: MemoryResourceOptions) -> Result<Self> {
        if native.is_null() {
            return Err(Error::Internal(
                "native memory-resource creation returned a null owner".into(),
            ));
        }
        Ok(Self {
            inner: Arc::new(MemoryResourceInner {
                native,
                cuda_context: options.cuda_context,
                #[cfg(feature = "rmm")]
                backend: MemoryResourceBackend::Generic,
            }),
        })
    }

    /// Queries the pinned adapter provenance and RMM pool retention. This is
    /// separate from the generic logical-byte ledger returned by [`Self::info`].
    #[cfg(feature = "rmm")]
    pub fn rmm_info(&self) -> Result<RmmResourceInfo> {
        if self.info()?.closed {
            return Err(Error::InvalidArgument("RMM resource is closed".into()));
        }
        let owner = match self.inner.backend {
            MemoryResourceBackend::Rmm(owner) => owner,
            MemoryResourceBackend::Generic => {
                return Err(Error::InvalidArgument(
                    "memory resource is not backed by the native RMM adapter".into(),
                ))
            }
        };
        let mut value = NativeRmmInfo::default();
        rmm_native_check(
            unsafe { cugeo_raster_rmm_adapter_info_impl(owner, &mut value) },
            "query RMM adapter",
        )?;
        if value.version_major != 26
            || value.version_minor != 8
            || value.version_patch != 0
            || value.cccl_version != 3_004_003
            || value.git_commit.iter().position(|byte| *byte == 0) != Some(40)
        {
            return Err(Error::Internal(
                "RMM adapter provenance does not match the pinned build".into(),
            ));
        }
        Ok(RmmResourceInfo {
            version_major: value.version_major,
            version_minor: value.version_minor,
            version_patch: value.version_patch,
            cccl_version: value.cccl_version,
            git_commit: "42d059f127b4a2aef21367930a0491de3a01bfc7",
            license: "Apache-2.0",
            cuda_context: value.cuda_context,
            device_ordinal: value.device_ordinal,
            initial_pool_size_bytes: value.initial_pool_size_bytes,
            maximum_pool_size_bytes: value.maximum_pool_size_bytes,
            current_pool_size_bytes: value.current_pool_size_bytes,
            allocation_calls: value.allocation_calls,
            deallocation_calls: value.deallocation_calls,
            allocation_failures: value.allocation_failures,
        })
    }

    pub fn info(&self) -> Result<MemoryResourceInfo> {
        #[cfg(feature = "cuda")]
        {
            let mut value = NativeMemoryResourceStats::default();
            native_check(
                unsafe {
                    cugeo_raster_memory_resource_get_info_impl(self.inner.native, &mut value)
                },
                "query memory resource",
            )?;
            value.try_into()
        }
        #[cfg(not(feature = "cuda"))]
        Err(Error::Unsupported(
            "CUDA memory resources require the cuda feature".into(),
        ))
    }

    /// Returns the ledger of a resource that a consumer on `context` can
    /// allocate `residency` memory from, with at least `min_alignment`-byte
    /// guaranteed alignment.
    ///
    /// The context is compared before any native call, so a resource bound
    /// to another context is refused here rather than by the native
    /// current-context check. A closed resource and every mismatch are
    /// [`Error::InvalidArgument`]; `what` names the consumer's use in the
    /// message. Other failures are those of [`Self::info`].
    #[cfg(feature = "cuda")]
    pub(crate) fn require_binding(
        &self,
        what: &str,
        residency: Residency,
        context: usize,
        min_alignment: usize,
    ) -> Result<MemoryResourceInfo> {
        if self.inner.cuda_context != context {
            return Err(Error::InvalidArgument(format!(
                "{what} memory resource is bound to another CUDA context"
            )));
        }
        let info = self.info()?;
        if info.closed {
            return Err(Error::InvalidArgument(format!(
                "{what} memory resource is closed"
            )));
        }
        if info.residency != residency {
            return Err(Error::InvalidArgument(format!(
                "{what} memory resource must have {residency} residency, not {}",
                info.residency
            )));
        }
        if info.guaranteed_alignment_bytes < min_alignment as u64 {
            return Err(Error::InvalidArgument(format!(
                "{what} memory resource guarantees {}-byte alignment; {min_alignment} is required",
                info.guaranteed_alignment_bytes
            )));
        }
        Ok(info)
    }

    /// Returns the ledgers of a device and a pinned-host resource that one
    /// consumer on `context` allocates from, each checked as
    /// [`Self::require_binding`] does with 1-byte alignment.
    ///
    /// Resources on different devices are [`Error::InvalidArgument`]; `what`
    /// names the consumer in every message.
    #[cfg(feature = "cuda")]
    pub(crate) fn require_pair_binding(
        what: &str,
        device_resource: &Self,
        pinned_resource: &Self,
        context: usize,
    ) -> Result<(MemoryResourceInfo, MemoryResourceInfo)> {
        for resource in [device_resource, pinned_resource] {
            native_check(
                unsafe { cugeo_raster_memory_resource_check_process_impl(resource.inner.native) },
                "validate resource creator process",
            )?;
        }
        let device = device_resource.require_binding(
            &format!("{what} device"),
            Residency::CudaDevice,
            context,
            1,
        )?;
        let pinned = pinned_resource.require_binding(
            &format!("{what} pinned"),
            Residency::PinnedHost,
            context,
            1,
        )?;
        if device.device_ordinal != pinned.device_ordinal {
            return Err(Error::InvalidArgument(format!(
                "{what} device and pinned memory resources must share one CUDA device"
            )));
        }
        Ok((device, pinned))
    }

    /// Explicitly destroys native resource state.  Other retained owners or
    /// outstanding leases make close fail without consuming this owner.
    pub fn close(&mut self) -> Result<()> {
        if Arc::strong_count(&self.inner) != 1 {
            return Err(Error::Buffer(
                "memory resource is retained by another owner or lease".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let status = unsafe { cugeo_raster_memory_resource_close_impl(self.inner.native) };
            if status == 2 {
                return Err(Error::Buffer(
                    "memory resource retains live allocations or pending frees".into(),
                ));
            }
            native_check(status, "close memory resource")?;
        }
        #[cfg(not(feature = "cuda"))]
        return Err(Error::Unsupported(
            "CUDA memory resources require the cuda feature".into(),
        ));
        #[cfg(feature = "cuda")]
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn native_handle(&self) -> *mut c_void {
        self.inner.native
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn require_process(&self) -> Result<()> {
        native_check(
            unsafe { cugeo_raster_memory_resource_check_process_impl(self.inner.native) },
            "validate resource creator process",
        )
    }

    /// Validate an ACTIVE exact-base allocation's logical forward span and
    /// guaranteed alignment. This does not reconcile records, order readiness,
    /// allocate, mutate or prove the provider's whole retained backing size.
    #[cfg(feature = "cuda")]
    pub(crate) fn validate_active_span(
        &self,
        pointer: *mut c_void,
        bytes: usize,
        alignment: usize,
    ) -> Result<()> {
        native_check(
            unsafe {
                super::native_resource::cugeo_raster_memory_resource_validate_active_span_impl(
                    self.inner.native,
                    pointer,
                    bytes,
                    alignment,
                )
            },
            "validate active resource allocation span",
        )
    }

    /// Original declared allocation extent of an open preallocated resource.
    /// Logical quotas and active suballocation spans do not change this fact.
    /// Raw callers must truthfully describe the registered region; transitive
    /// provider retention outside that region is not measured.
    #[cfg(feature = "cuda")]
    pub(crate) fn preallocated_extent(&self) -> Result<usize> {
        let mut value = 0;
        native_check(
            unsafe {
                super::native_resource::cugeo_raster_memory_resource_preallocated_extent_impl(
                    self.inner.native,
                    &mut value,
                )
            },
            "query registered preallocated backing extent",
        )?;
        Ok(value)
    }

    /// Aggregate issued host-wait calls across this resource's clients,
    /// including readiness and failure drains. Snapshots do not isolate one
    /// operation or measure time; device stream joins are excluded.
    #[cfg(feature = "cuda")]
    pub(crate) fn host_waits(&self) -> Result<u64> {
        let mut value = 0;
        native_check(
            unsafe {
                super::native_resource::cugeo_raster_memory_resource_host_waits_impl(
                    self.inner.native,
                    &mut value,
                )
            },
            "query aggregate resource host waits",
        )?;
        Ok(value)
    }

    /// Orders an active allocation's readiness before use on `stream`.
    #[cfg(feature = "cuda")]
    pub(crate) fn order_allocation(&self, pointer: *mut c_void, stream: usize) -> Result<()> {
        native_check(
            unsafe {
                super::native_resource::cugeo_raster_memory_resource_order_allocation_impl(
                    self.inner.native,
                    pointer,
                    stream,
                )
            },
            "order resource allocation readiness",
        )
    }

    /// Frees an eligible allocation after all its uses and waits for that free's
    /// owned event. Other records, including quarantines, are never retired.
    /// The supplied stream must remain live for this call.
    #[cfg(feature = "cuda")]
    pub(crate) unsafe fn retire(
        &self,
        pointer: *mut c_void,
        bytes: usize,
        alignment: usize,
        stream: usize,
    ) -> Result<()> {
        native_check(
            unsafe {
                super::native_resource::cugeo_raster_memory_resource_retire_impl(
                    self.inner.native,
                    pointer,
                    bytes,
                    alignment,
                    stream,
                )
            },
            "retire resource allocation",
        )
    }

    /// Allocates through the configured native resource.  A zero alignment
    /// means that an upstream codec did not specify one; the resource's
    /// documented guaranteed alignment remains authoritative. Pinned memory is
    /// host-ready on return. Device readiness is ordered on `stream`.
    /// The stream must be live in the owning context during this call. Before
    /// use on another stream the caller establishes an allocation dependency.
    /// Before free, all last uses must precede the supplied free stream. Before
    /// dropping an owner with active allocations, all their uses must complete.
    /// Stream 0 is valid; raw stream liveness is a caller precondition.
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn allocate(
        &self,
        bytes: usize,
        alignment: usize,
        stream: usize,
    ) -> Result<*mut c_void> {
        if bytes == 0 {
            return Err(Error::InvalidArgument(
                "memory allocation size must be nonzero".into(),
            ));
        }
        if alignment != 0 && !alignment.is_power_of_two() {
            return Err(Error::InvalidArgument(
                "memory allocation alignment must be zero or a power of two".into(),
            ));
        }
        let mut output = ptr::null_mut();
        native_check(
            unsafe {
                cugeo_raster_memory_resource_allocate_impl(
                    self.inner.native,
                    bytes,
                    alignment,
                    stream,
                    &mut output,
                )
            },
            "allocate from memory resource",
        )?;
        if output.is_null() {
            return Err(Error::Internal(
                "memory resource returned a null allocation".into(),
            ));
        }
        Ok(output)
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) unsafe fn free(
        &self,
        pointer: *mut c_void,
        bytes: usize,
        alignment: usize,
        stream: usize,
    ) -> Result<()> {
        native_check(
            unsafe {
                cugeo_raster_memory_resource_free_impl(
                    self.inner.native,
                    pointer,
                    bytes,
                    alignment,
                    stream,
                )
            },
            "free to memory resource",
        )
    }
}

fn validate_preallocated(options: MemoryResourceOptions, memory: PreallocatedMemory) -> Result<()> {
    if memory.data.is_null() || memory.owner.is_null() {
        return Err(Error::InvalidArgument(
            "preallocated memory data and owner must be non-null".into(),
        ));
    }
    if memory.extent_bytes < options.hard_capacity_bytes {
        return Err(Error::Buffer(format!(
            "preallocated extent {} is smaller than hard capacity {}",
            memory.extent_bytes, options.hard_capacity_bytes
        )));
    }
    if memory.allocation_alignment == 0
        || !memory.allocation_alignment.is_power_of_two()
        || memory.allocation_alignment < options.guaranteed_alignment
        || memory.data as usize % memory.allocation_alignment != 0
    {
        return Err(Error::InvalidArgument(
            "preallocated memory does not satisfy its declared/resource alignment".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_request(bytes: usize, alignment: usize) -> Result<()> {
    if bytes == 0 {
        return Err(Error::InvalidArgument(
            "memory admission size must be nonzero".into(),
        ));
    }
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(Error::InvalidArgument(
            "memory admission alignment must be a nonzero power of two".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) fn native_check(code: c_int, operation: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else if code == 1 {
        Err(Error::InvalidArgument(format!(
            "{operation} rejected its contract"
        )))
    } else if code == 2 {
        Err(Error::ResourceLimit(format!(
            "{operation} exhausted capacity or its bounded tracker"
        )))
    } else if code == 3 {
        Err(Error::CudaUnavailable(format!(
            "{operation} requires the owning CUDA context"
        )))
    } else if code == 4 {
        Err(Error::Internal(format!(
            "{operation} was rejected by the native adapter callback"
        )))
    } else if code == 5 {
        Err(Error::ResourceLimit(format!(
            "{operation} was rejected by its bounded backing allocator"
        )))
    } else if code >= 1000 {
        crate::cuda::check_raw(code - 1000, operation)
    } else {
        Err(Error::Cuda(format!(
            "{operation} failed with native CUDA status {code}"
        )))
    }
}

#[cfg(feature = "rmm")]
fn rmm_native_check(code: u32, operation: &str) -> Result<()> {
    match code {
        0 => Ok(()),
        1 => Err(Error::InvalidArgument(format!(
            "{operation} rejected its contract"
        ))),
        2 => Err(Error::Unsupported(format!("{operation} is unavailable"))),
        8 => Err(Error::ResourceLimit(format!(
            "{operation} exhausted its bounded pool"
        ))),
        5 => Err(Error::CudaUnavailable(format!(
            "{operation} requires the owning CUDA context"
        ))),
        6 => Err(Error::Cuda(format!("{operation} failed in CUDA or RMM"))),
        _ => Err(Error::Internal(format!("{operation} failed internally"))),
    }
}

impl std::fmt::Debug for MemoryResource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MemoryResource")
            .field("native", &self.inner.native)
            .finish_non_exhaustive()
    }
}

#[cfg(all(test, feature = "cuda"))]
mod control_size_tests {
    use super::*;

    #[test]
    #[ignore = "requires an isolated process with an uninitialized CUDA driver"]
    fn control_query_rejects_invalid_capacity_without_cuda_initialization() {
        extern "C" {
            fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        }
        let mut context = ptr::null_mut();
        assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 3);
        assert!(matches!(
            MemoryResource::control_bytes(0),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            MemoryResource::control_bytes(usize::MAX),
            Err(Error::ResourceLimit(_))
        ));
        let query = |capacity| -> Result<usize> {
            let mut native = usize::MAX;
            native_check(
                unsafe {
                    super::super::native_resource::cugeo_raster_memory_resource_control_bytes_impl(
                        capacity,
                        &mut native,
                    )
                },
                "query native resource controls",
            )?;
            Ok(native)
        };
        assert!(matches!(query(0), Err(Error::InvalidArgument(_))));
        assert!(matches!(query(usize::MAX), Err(Error::ResourceLimit(_))));
        for capacity in [1, 3, 1024] {
            let native = query(capacity).unwrap();
            assert!(native > 0);
            assert_eq!(
                MemoryResource::control_bytes(capacity).unwrap(),
                native + std::mem::size_of::<MemoryResourceInner>()
            );
        }
        assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 3);
        assert!(context.is_null());
    }
}
