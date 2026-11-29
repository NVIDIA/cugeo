// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::tests::config;
use super::*;
use crate::memory_resource::{MemoryAdmission, MemoryAdmissionResult};
use std::ffi::{c_int, c_void};

extern "C" {
    fn cuInit(flags: u32) -> c_int;
    fn cuCtxCreate_v2(context: *mut *mut c_void, flags: u32, device: c_int) -> c_int;
    fn cuCtxDestroy_v2(context: *mut c_void) -> c_int;
    fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
}

struct Context(usize, usize);
impl Context {
    fn new() -> Self {
        unsafe {
            assert_eq!(cuInit(0), 0);
            let mut previous = std::ptr::null_mut();
            assert_eq!(cuCtxGetCurrent(&mut previous), 0);
            let mut current = std::ptr::null_mut();
            assert_eq!(cuCtxCreate_v2(&mut current, 0, 0), 0);
            Self(current as usize, previous as usize)
        }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            assert_eq!(cuCtxSetCurrent(self.0 as *mut c_void), 0);
            assert_eq!(cuCtxDestroy_v2(self.0 as *mut c_void), 0);
            assert_eq!(cuCtxSetCurrent(self.1 as *mut c_void), 0);
        }
    }
}

// On-demand GPU: capture-before-try must observe changes even before wait registration.
#[test]
#[ignore = "requires admitted CUDA driver and memory-resource runtime"]
fn initialization_controls_wake_on_publication_replacement_and_shutdown() {
    let context = Context::new();
    let native = config(context.0, None).device_bytes();
    for action in ["publish", "replace", "shutdown"] {
        let registry = Registry::new();
        let admission = MemoryAdmission::try_new(native, 4).unwrap();
        let MemoryAdmissionResult::Acquired(mut held) = admission.try_admit(native, 4).unwrap()
        else {
            panic!()
        };
        registry
            .configure(&config(context.0, Some(admission.clone())))
            .unwrap();
        assert!(matches!(
            registry.lookup().unwrap(),
            PoolAcquisition::WouldBlock
        ));
        let (result, availability) = registry.lookup_control(true).unwrap();
        assert!(matches!(result, PoolAcquisition::WouldBlock));
        let availability = availability.unwrap();
        match action {
            "publish" => {
                held.close().unwrap();
                let PoolAcquisition::Acquired(pool) = registry.lookup().unwrap() else {
                    panic!()
                };
                assert_eq!(pool.info().unwrap().warmed_states, 0);
                assert_eq!(admission.info().unwrap().current_bytes, native);
                assert_eq!(admission.info().unwrap().acquired, 2);
            }
            "replace" => {
                let replacement = MemoryAdmission::try_new(native, 4).unwrap();
                registry
                    .configure(&config(context.0, Some(replacement.clone())))
                    .unwrap();
                let PoolAcquisition::Acquired(_) = registry.lookup().unwrap() else {
                    panic!()
                };
                assert_eq!(replacement.info().unwrap().current_bytes, native);
                assert_eq!(admission.info().unwrap().current_bytes, native);
            }
            "shutdown" => registry.shutdown().unwrap(),
            _ => unreachable!(),
        }
        // Keep N unavailable on the captured owner: a capacity-only wake would hang.
        availability.wait().unwrap();
        if action == "shutdown" {
            assert!(matches!(registry.lookup(), Err(Error::InvalidArgument(_))));
        } else {
            assert!(matches!(
                registry.lookup().unwrap(),
                PoolAcquisition::Acquired(_)
            ));
        }
        registry.shutdown().unwrap();
        held.close().unwrap();
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }
}

#[test]
#[ignore = "requires admitted CUDA driver and memory-resource runtime"]
fn impossible_initialization_is_resource_only_for_waiting_reader() {
    let context = Context::new();
    let registry = Registry::new();
    let admission = MemoryAdmission::try_new(1, 4).unwrap();
    registry
        .configure(&config(context.0, Some(admission.clone())))
        .unwrap();
    assert!(matches!(
        registry.lookup().unwrap(),
        PoolAcquisition::WouldBlock
    ));
    assert!(matches!(
        registry.lookup_control(true),
        Err(Error::ResourceLimit(_))
    ));
    assert_eq!(admission.info().unwrap().acquired, 0);
    registry.shutdown().unwrap();
}
