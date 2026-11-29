// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// One retained staging or scratch allocation, from the driver or from the
/// caller resource of its residency.
struct ScratchBuffer {
    pointer: *mut u8,
    bytes: usize,
    allocations: usize,
    residency: Residency,
}

#[cfg(test)]
thread_local! {
    static INJECT_ALLOCATION_STATUS: std::cell::Cell<c_int> = const { std::cell::Cell::new(0) };
}

fn scratch_allocation_status(
    residency: Residency,
    pointer: &mut *mut c_void,
    bytes: usize,
) -> c_int {
    #[cfg(test)]
    {
        let injected = INJECT_ALLOCATION_STATUS.with(|status| status.replace(0));
        if injected != 0 {
            return injected;
        }
    }
    match residency {
        Residency::PinnedHost => unsafe { cudaHostAlloc(pointer, bytes, CUDA_HOST_ALLOC_DEFAULT) },
        _ => unsafe { cudaMalloc(pointer, bytes) },
    }
}

impl ScratchBuffer {
    const fn empty(residency: Residency) -> Self {
        Self {
            pointer: ptr::null_mut(),
            bytes: 0,
            allocations: 0,
            residency,
        }
    }

    const fn alignment(&self) -> usize {
        match self.residency {
            Residency::PinnedHost => PINNED_STAGING_ALIGNMENT,
            _ => DEVICE_SCRATCH_ALIGNMENT,
        }
    }

    fn allocate(
        &mut self,
        bytes: usize,
        resource: Option<&MemoryResource>,
        stream: usize,
        what: &str,
    ) -> Result<()> {
        let bytes = align_up(bytes, ALLOCATION_GRANULE, SIZE_OVERFLOW)?;
        let pointer = match resource {
            Some(resource) => resource.allocate(bytes, self.alignment(), stream)?,
            None => {
                let mut pointer = ptr::null_mut();
                let call = match self.residency {
                    Residency::PinnedHost => "cudaHostAlloc",
                    _ => "cudaMalloc",
                };
                let status = scratch_allocation_status(self.residency, &mut pointer, bytes);
                crate::cuda::check_raw(status, &format!("{call}({bytes}) for {what}"))?;
                pointer
            }
        };
        self.pointer = pointer.cast();
        self.bytes = bytes;
        self.allocations += 1;
        Ok(())
    }

    /// Free the allocation, if any, and leave the buffer empty. A resource
    /// free is ordered on `stream` and stays charged until it completes.
    fn release(&mut self, resource: Option<&MemoryResource>, stream: usize) -> Result<()> {
        if self.pointer.is_null() {
            return Ok(());
        }
        let pointer = std::mem::replace(&mut self.pointer, ptr::null_mut());
        let bytes = std::mem::take(&mut self.bytes);
        match resource {
            Some(resource) => unsafe {
                resource.free(pointer.cast(), bytes, self.alignment(), stream)
            },
            None => {
                let status = match self.residency {
                    Residency::PinnedHost => unsafe { cudaFreeHost(pointer.cast()) },
                    _ => unsafe { cudaFree(pointer.cast()) },
                };
                if status != 0 {
                    std::process::abort();
                }
                Ok(())
            }
        }
    }
}
