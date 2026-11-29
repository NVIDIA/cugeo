// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) struct DeviceAllocation {
    pointer: usize,
    context: usize,
    creator_pid: u32,
    bytes: usize,
    stream: usize,
    resource: Option<MemoryResource>,
    _charge: Option<Charge>,
}

impl DeviceAllocation {
    pub(crate) fn resource(
        bytes: usize,
        context: usize,
        stream: usize,
        resource: &MemoryResource,
    ) -> Result<Self> {
        Self::new(bytes, context, stream, Some(resource), None)
    }

    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.pointer as *mut u8
    }

    fn new(
        bytes: usize,
        context: usize,
        stream: usize,
        resource: Option<&MemoryResource>,
        account: Option<&Arc<Account>>,
    ) -> Result<Self> {
        let (pointer, charge) = if let Some(resource) = resource {
            (resource.allocate(bytes, 4, stream)? as usize, None)
        } else {
            let charge = account
                .expect("standalone allocation account")
                .charge(bytes)
                .ok_or_else(|| {
                    Error::ResourceLimit(
                        "resource limit: JPEG2000 aggregate native capacity exhausted".into(),
                    )
                })?;
            let mut pointer = ptr::null_mut();
            crate::cuda::check_raw(
                unsafe { cugeo_raster_layout_cuda_malloc_impl(bytes, &mut pointer) },
                "allocate JPEG2000 batch arena",
            )?;
            (pointer as usize, Some(charge))
        };
        Ok(Self {
            pointer,
            context,
            creator_pid: std::process::id(),
            bytes,
            stream,
            resource: resource.cloned(),
            _charge: charge,
        })
    }

    fn order_on(&self, stream: usize) -> Result<()> {
        if let Some(resource) = &self.resource {
            resource.order_allocation(self.pointer as *mut c_void, stream)?;
        }
        Ok(())
    }

    fn order_retirement_after(&self, gather: &GatherExecution) -> Result<()> {
        unsafe { crate::layout_cuda::order_execution_on(gather.handle, self.stream) }
    }
}
impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
        if crate::cuda::with_context(self.context, || {
            if let Some(resource) = &self.resource {
                unsafe { resource.retire(self.pointer as *mut c_void, self.bytes, 4, self.stream) }
            } else {
                crate::cuda::check(
                    unsafe { cugeo_raster_layout_cuda_free_impl(self.pointer as *mut c_void) },
                    "free JPEG2000 batch arena",
                )
            }
        })
        .is_err()
        {
            std::process::abort();
        }
    }
}

struct MappingAllocation {
    host: usize,
    device: DeviceAllocation,
    capacity: usize,
    pinned_resource: Option<MemoryResource>,
}
impl MappingAllocation {
    fn new(
        requests: usize,
        words_per_request: usize,
        context: usize,
        stream: usize,
        resources: Option<&(MemoryResource, MemoryResource)>,
        account: Option<&Arc<Account>>,
    ) -> Result<Self> {
        let bytes = checked_mul(
            checked_mul(requests, words_per_request, "batch mapping words")?,
            std::mem::size_of::<u32>(),
            "batch mapping bytes",
        )?;
        let device =
            DeviceAllocation::new(bytes, context, stream, resources.map(|r| &r.0), account)?;
        let host = if let Some((_, pinned)) = resources {
            pinned.allocate(bytes, 4, stream)?
        } else {
            let mut host = ptr::null_mut();
            crate::cuda::check_raw(
                unsafe { cudaHostAlloc(&mut host, bytes, 0) },
                "allocate pinned batch mapping",
            )?;
            host
        };
        Ok(Self {
            host: host as usize,
            device,
            capacity: requests,
            pinned_resource: resources.map(|r| r.1.clone()),
        })
    }
}
impl Drop for MappingAllocation {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.device.creator_pid);
        if crate::cuda::with_context(self.device.context, || {
            if let Some(resource) = &self.pinned_resource {
                unsafe {
                    resource.retire(
                        self.host as *mut c_void,
                        self.device.bytes,
                        4,
                        self.device.stream,
                    )
                }
            } else {
                crate::cuda::check(
                    unsafe { cudaFreeHost(self.host as *mut c_void) },
                    "free pinned batch mapping",
                )
            }
        })
        .is_err()
        {
            std::process::abort();
        }
    }
}

struct BandMap {
    ready: crate::cuda::CudaEvent,
    allocation: MappingAllocation,
    indexes: Box<[u32]>,
    _lane: Arc<BatchLane>,
}

// The ready event and map contents are immutable after publication. Operations
// order their CUDA work in the captured context before using this allocation.
unsafe impl Send for BandMap {}
unsafe impl Sync for BandMap {}

impl BandMap {
    fn upload(
        indexes: &[u32],
        options: Jpeg2000BatchOptions,
        lane: Arc<BatchLane>,
        resources: Option<&(MemoryResource, MemoryResource)>,
    ) -> Result<Self> {
        let stream = lane.stream()?;
        let mut retained = Vec::new();
        retained
            .try_reserve_exact(indexes.len())
            .map_err(|_| Error::ResourceLimit("JPEG2000 band map host allocation failed".into()))?;
        retained.extend_from_slice(indexes);
        let allocation =
            MappingAllocation::new(indexes.len(), 1, options.context, stream, resources, None)?;
        unsafe {
            ptr::copy_nonoverlapping(indexes.as_ptr(), allocation.host as *mut u32, indexes.len());
        }
        let ready = unsafe {
            crate::layout_cuda::upload_band_map(
                options.context,
                allocation.device.pointer as *mut c_void,
                allocation.host as *const c_void,
                allocation.device.bytes,
                stream,
            )?
        };
        Ok(Self {
            ready,
            allocation,
            indexes: retained.into_boxed_slice(),
            _lane: lane,
        })
    }
}
