// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Context accounting through the public memory-observation API.
use super::*;

impl Context {
    /// Global residency is driver total less free bytes at the process's latest
    /// free-memory/work-sizing reading, or 0 before its first reading. It includes
    /// other CUDA users and does not bound admission. This call reads no device
    /// memory and reserves no capacity; its context lock may wait for active work.
    ///
    /// # Errors
    /// Propagates native query failures; `DEVICE_ERROR` for inconsistent ABI size,
    /// provider or device identity.
    pub fn memory_info(&self) -> Result<MemoryInfo> {
        read(
            self.inner.client.api.memory_info,
            self.inner.handle.as_ptr(),
            self.inner.client.api.build.provider,
        )
    }
}

fn read(get: raw::GetMemoryInfo, handle: raw::Handle, provider: u32) -> Result<MemoryInfo> {
    let mut out = MemoryInfo::default();
    let mut diagnostic = raw::Diagnostic::default();
    // SAFETY: Context keeps its trusted native library and handle alive; the
    // initialized, correctly sized output descriptors are borrowed for this call.
    checked(
        unsafe { get(handle, &mut out, &mut diagnostic) },
        &diagnostic,
    )?;
    if out.struct_size != std::mem::size_of::<MemoryInfo>() as u32
        || out.provider != provider
        || out.device_ordinal < 0
    {
        return Err(Error::new(
            3,
            "invalid native memory snapshot identity or ABI",
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn snapshot(
        mode: raw::Handle,
        out: *mut MemoryInfo,
        d: *mut raw::Diagnostic,
    ) -> i32 {
        // A host-only ABI double: `mode` is a tag and is never dereferenced.
        let out = unsafe { &mut *out };
        assert_eq!(out.struct_size as usize, std::mem::size_of::<MemoryInfo>());
        assert_eq!(out.reserved, [0; 4]);
        out.provider = 1;
        out.device_ordinal = 0;
        out.owned_device_bytes = 20;
        out.owned_device_peak_bytes = 40;
        out.owned_device_limit = 100;
        out.host_reserved_bytes = 3;
        out.host_reserved_peak_bytes = 7;
        out.host_limit = 10;
        out.host_kept_bytes = 2;
        out.global_residency_bytes = 1000;
        match mode as usize {
            1 => out.provider = 2,
            2 => out.device_ordinal = -1,
            3 => out.struct_size -= 1,
            4 => out.struct_size = 0,
            5 => {
                unsafe {
                    (*d).message[0] = b'x' as _;
                }
                return 7;
            }
            _ => {}
        }
        0
    }

    #[test]
    fn observes_external_pressure_without_turning_a_snapshot_into_admission() {
        let m = read(snapshot, std::ptr::null_mut(), 1).unwrap();
        assert_eq!(
            (
                m.owned_device_bytes,
                m.owned_device_peak_bytes,
                m.owned_device_limit
            ),
            (20, 40, 100)
        );
        assert_eq!(
            (
                m.host_reserved_bytes,
                m.host_reserved_peak_bytes,
                m.host_limit,
                m.host_kept_bytes
            ),
            (3, 7, 10, 2)
        );
        assert_eq!(m.global_residency_bytes, 1000);
    }

    #[test]
    fn rejects_wrong_identity_and_failed_observation() {
        for mode in 1..=4 {
            assert_eq!(
                read(snapshot, mode as raw::Handle, 1).unwrap_err().status,
                3
            );
        }
        let error = read(snapshot, 5usize as raw::Handle, 1).unwrap_err();
        assert_eq!((error.status, error.message.as_str()), (7, "x"));
    }
}
