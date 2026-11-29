// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::interface::{Api, MemoryInfo, INTERFACE};
#[cfg(feature = "cuda")]
use super::interface::{DeviceGrid, DeviceLaunch};
#[cfg(feature = "cuda")]
use super::interface::{GridRequest, PreparedView};
use crate::{Error, Result};
use std::ffi::{c_char, c_int, c_void, CStr, CString};

#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(library: *mut c_void) -> c_int;
    fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
}
#[repr(C)]
struct DlInfo {
    name: *const c_char,
    base: *mut c_void,
    symbol: *const c_char,
    address: *mut c_void,
}

struct Library(usize);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0 as *mut c_void);
        }
    }
}

pub(super) struct Native {
    owner: usize,
    api: Api,
    _library: Library,
}
impl Drop for Native {
    fn drop(&mut self) {
        unsafe {
            (self.api.close)(self.owner as *mut c_void);
        }
    }
}

fn status(code: u32, message: &[c_char]) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let text = unsafe { CStr::from_ptr(message.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Err(match code {
        1 => Error::InvalidArgument(text),
        2 => Error::Unsupported(text),
        3 => Error::Buffer(text),
        4 => Error::Io(text),
        8 => Error::ResourceLimit(text),
        _ => Error::Internal(format!("physical artifact status {code}: {text}")),
    })
}

impl Native {
    pub(super) fn has_device(&self) -> bool {
        self.api.device_enqueue.is_some()
    }
    #[cfg(feature = "cuda")]
    pub(super) fn prepare_device(&self) -> Result<DeviceLaunch> {
        use std::mem::{offset_of, size_of};
        let (Some(layout), Some(prepare), Some(launch)) = (
            self.api.device_layout,
            self.api.device_prepare,
            self.api.device_enqueue,
        ) else {
            return Err(Error::Unsupported(
                "missing-capability: physical artifact has no CUDA producer".into(),
            ));
        };
        let expected = [
            size_of::<DeviceGrid>(),
            offset_of!(DeviceGrid, rows),
            offset_of!(DeviceGrid, raw),
            offset_of!(DeviceGrid, heights),
            offset_of!(DeviceGrid, tree),
            offset_of!(DeviceGrid, metadata),
            offset_of!(DeviceGrid, output),
            offset_of!(DeviceGrid, status),
            offset_of!(DeviceGrid, width),
            offset_of!(DeviceGrid, height),
            offset_of!(DeviceGrid, raw_count),
            offset_of!(DeviceGrid, pixel_offset),
            offset_of!(DeviceGrid, pixel_step),
            offset_of!(DeviceGrid, tiles),
            crate::terrain::ray::DEVICE_INTERFACE,
        ];
        let mut actual = [usize::MAX; 15];
        if unsafe { layout(actual.as_mut_ptr(), actual.len()) } != 0 || actual != expected {
            return Err(Error::Unsupported(
                "physical artifact CUDA descriptor mismatch".into(),
            ));
        }
        crate::cuda::check(
            unsafe { prepare() },
            "prepare optional physical CUDA kernel",
        )?;
        Ok(launch)
    }
    pub(super) fn load() -> Result<Self> {
        let path = if let Some(path) = std::env::var_os("CUGEO_RASTER_SENTINEL2_PHYSICAL_LIBRARY") {
            std::path::PathBuf::from(path)
        } else {
            let mut info = DlInfo {
                name: std::ptr::null(),
                base: std::ptr::null_mut(),
                symbol: std::ptr::null(),
                address: std::ptr::null_mut(),
            };
            if unsafe { dladdr(Self::prepare as *const c_void, &mut info) } == 0
                || info.name.is_null()
            {
                return Err(Error::Unsupported(
                    "cannot locate optional Sentinel physical artifact".into(),
                ));
            }
            let path = unsafe { CStr::from_ptr(info.name) }.to_string_lossy();
            std::path::Path::new(path.as_ref()).with_file_name("libcugeo_sentinel2_physical.so")
        };
        let path = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| Error::InvalidArgument("physical artifact path NUL".into()))?;
        let pointer = unsafe { dlopen(path.as_ptr(), 2) };
        if pointer.is_null() {
            return Err(Error::Unsupported(
                "optional Sentinel physical artifact unavailable".into(),
            ));
        }
        let library = Library(pointer as usize);
        let symbol = unsafe { dlsym(pointer, c"cugeo_sentinel2_physical_api".as_ptr()) };
        if symbol.is_null() {
            return Err(Error::Unsupported(
                "Sentinel physical artifact interface unavailable".into(),
            ));
        }
        let entry: unsafe extern "C" fn(u32, usize) -> *const Api =
            unsafe { std::mem::transmute(symbol) };
        let api = unsafe { entry(INTERFACE, std::mem::size_of::<Api>()).as_ref() }
            .filter(|api| api.size == std::mem::size_of::<Api>() && api.version == INTERFACE)
            .copied()
            .ok_or_else(|| {
                Error::Unsupported("Sentinel physical artifact interface mismatch".into())
            })?;
        if [
            api.device_layout.is_some(),
            api.device_prepare.is_some(),
            api.device_enqueue.is_some(),
        ]
        .iter()
        .any(|&present| present != api.device_enqueue.is_some())
        {
            return Err(Error::Unsupported(
                "physical artifact has an incomplete CUDA interface".into(),
            ));
        }
        Ok(Self {
            owner: 0,
            api,
            _library: library,
        })
    }
    pub(super) fn prepare(mut self, configuration: &str, budget: usize) -> Result<Self> {
        let mut owner = std::ptr::null_mut();
        let mut message = [0; 512];
        let code = unsafe {
            (self.api.prepare)(
                configuration.as_ptr(),
                configuration.len(),
                budget,
                &mut owner,
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if code != 0 {
            if !owner.is_null() {
                unsafe {
                    (self.api.close)(owner);
                }
            }
            status(code, &message)?;
        }
        if owner.is_null() {
            return Err(Error::Internal(
                "physical artifact returned no prepared owner".into(),
            ));
        }
        self.owner = owner as usize;
        Ok(self)
    }
    pub(super) fn memory(&self) -> Result<MemoryInfo> {
        let mut facts = MemoryInfo::default();
        status(
            unsafe { (self.api.memory)(self.owner as *const c_void, std::ptr::null(), &mut facts) },
            &[0; 512],
        )?;
        Ok(facts)
    }
    pub(super) fn inspect(&self, available: usize) -> Result<String> {
        let mut required = 0;
        let message = [0; 512];
        status(
            unsafe {
                (self.api.inspect)(
                    self.owner as *const c_void,
                    std::ptr::null_mut(),
                    0,
                    &mut required,
                )
            },
            &message,
        )?;
        if required == 0 || required > isize::MAX as usize {
            return Err(Error::Internal("invalid physical inspection extent".into()));
        }
        if required.checked_mul(2).is_none_or(|n| n > available) {
            return Err(Error::ResourceLimit(
                "physical inspection copy exceeds memory budget".into(),
            ));
        }
        let mut buffer = vec![0; required];
        status(
            unsafe {
                (self.api.inspect)(
                    self.owner as *const c_void,
                    buffer.as_mut_ptr(),
                    buffer.len(),
                    &mut required,
                )
            },
            &message,
        )?;
        let text = unsafe { CStr::from_ptr(buffer.as_ptr()) }
            .to_str()
            .map_err(|_| Error::Internal("physical inspection UTF-8".into()))?;
        Ok(text.to_owned())
    }
    #[cfg(feature = "cuda")]
    pub(super) fn grid(&self, request: GridRequest) -> Result<NativeGrid<'_>> {
        let mut message = [0; 512];
        let mut owner = std::ptr::null_mut();
        let mut view = PreparedView {
            rows: std::ptr::null(),
            raw: std::ptr::null(),
            raw_count: 0,
            source_shape: [0; 2],
        };
        let code = unsafe {
            (self.api.grid_prepare)(
                self.owner as *const c_void,
                &request,
                &mut owner,
                &mut view,
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if code != 0 {
            if !owner.is_null() {
                unsafe {
                    (self.api.grid_close)(owner);
                }
            }
            status(code, &message)?;
        }
        if owner.is_null() {
            return Err(Error::Internal(
                "physical grid preparation returned no owner".into(),
            ));
        }
        Ok(NativeGrid {
            owner,
            native: self,
            view,
        })
    }
}
#[cfg(feature = "cuda")]
pub(super) struct NativeGrid<'a> {
    owner: *mut c_void,
    native: &'a Native,
    pub(super) view: PreparedView,
}
#[cfg(feature = "cuda")]
impl Drop for NativeGrid<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.native.api.grid_close)(self.owner);
        }
    }
}
