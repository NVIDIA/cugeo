// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::context::current_context;
use crate::{Error, Result};
use std::ffi::{c_char, c_int, c_ulonglong, c_void};
use std::sync::OnceLock;

type GetId = unsafe extern "C" fn(*mut c_void, *mut c_ulonglong) -> c_int;

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

struct DriverLibrary(usize);

impl Drop for DriverLibrary {
    fn drop(&mut self) {
        unsafe { dlclose(self.0 as *mut c_void) };
    }
}

struct DriverIdentity {
    get_id: GetId,
    _library: DriverLibrary,
}

impl DriverIdentity {
    fn load() -> Option<Self> {
        // RTLD_NOW is 2 on Linux; RTLD_LOCAL is the default. Keep the dlopen
        // reference with the pointer, including when another CUDA owner unloads.
        let handle = unsafe { dlopen(c"libcuda.so.1".as_ptr(), 2) };
        if handle.is_null() {
            return None;
        }
        let library = DriverLibrary(handle as usize);
        let symbol = unsafe { dlsym(handle, c"cuCtxGetId".as_ptr()) };
        if symbol.is_null() {
            return None;
        }
        Some(Self {
            get_id: unsafe { std::mem::transmute::<*mut c_void, GetId>(symbol) },
            _library: library,
        })
    }

    fn query(&self, context: usize) -> Result<c_ulonglong> {
        let mut id = 0;
        driver_result(unsafe { (self.get_id)(context as *mut c_void, &mut id) })?;
        Ok(id)
    }
}

#[derive(Default)]
struct Resolver(OnceLock<Option<DriverIdentity>>);

impl Resolver {
    fn resolve(&self, load: impl FnOnce() -> Option<DriverIdentity>) -> Result<&DriverIdentity> {
        self.0
            .get_or_init(load)
            .as_ref()
            .ok_or_else(|| Error::Unsupported("missing capability: CUDA driver cuCtxGetId".into()))
    }
}

static RESOLVER: Resolver = Resolver(OnceLock::new());

fn driver_result(code: c_int) -> Result<()> {
    let message = || format!("CUDA context identity failed with driver code {code}");
    match code {
        0 => Ok(()),
        1 | 201 | 709 => Err(Error::InvalidArgument(message())),
        801 => Err(Error::Unsupported(format!(
            "missing capability: {}",
            message()
        ))),
        _ => Err(Error::Cuda(message())),
    }
}

fn query(context: usize) -> Result<c_ulonglong> {
    RESOLVER.resolve(DriverIdentity::load)?.query(context)
}

/// A borrowed context's process and driver-issued lifetime identity.
///
/// The context must remain live through capture, validation and every use of
/// its access handle. This value owns no context and performs no CUDA cleanup.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ContextIdentity {
    pid: u32,
    id: c_ulonglong,
    context: usize,
}

impl ContextIdentity {
    /// Capture the calling thread's non-null current context without changing
    /// it. Current-context failures or absence are CudaUnavailable. Missing
    /// identity capability is Unsupported; invalid identity-query contexts are
    /// InvalidArgument; other identity-query driver errors are Cuda.
    pub(crate) fn capture() -> Result<Self> {
        Self::capture_with(std::process::id, current_context, query)
    }

    /// Process plus driver ID is the lifetime key; the raw handle is metadata.
    pub(crate) fn key(self) -> (u32, c_ulonglong) {
        (self.pid, self.id)
    }

    pub(crate) fn context(self) -> usize {
        self.context
    }

    /// Reject a foreign PID before loader synchronization or CUDA access, then
    /// require the exact live context and driver ID to be current. The caller
    /// must keep the borrowed context alive; external destruction is not recovered.
    pub(crate) fn validate(self) -> Result<()> {
        self.validate_with(std::process::id, current_context, query)
    }

    fn capture_with(
        pid: impl FnOnce() -> u32,
        current: impl FnOnce() -> Result<usize>,
        query: impl FnOnce(usize) -> Result<c_ulonglong>,
    ) -> Result<Self> {
        let pid = pid();
        let context = current()?;
        if context == 0 {
            return Err(Error::CudaUnavailable("no CUDA context is current".into()));
        }
        Ok(Self {
            pid,
            id: query(context)?,
            context,
        })
    }

    fn validate_with(
        self,
        pid: impl FnOnce() -> u32,
        current: impl FnOnce() -> Result<usize>,
        query: impl FnOnce(usize) -> Result<c_ulonglong>,
    ) -> Result<()> {
        if self.pid != pid() {
            return Err(Error::InvalidArgument(
                "CUDA context identity belongs to another process".into(),
            ));
        }
        let context = current()?;
        if context != self.context {
            return Err(Error::InvalidArgument(
                "CUDA context identity is not current".into(),
            ));
        }
        if query(context)? != self.id {
            return Err(Error::InvalidArgument(
                "CUDA context lifetime identity differs".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    // On-demand tier in test-gpu.sh's CUDA-linked library run; providers call no driver.
    #[test]
    fn binary_has_no_hard_identity_driver_symbols() {
        let output = std::process::Command::new("readelf")
            .args(["--wide", "--symbols"])
            .arg(std::env::current_exe().unwrap())
            .output()
            .expect("readelf is required for the optional driver symbol guard");
        assert!(output.status.success());
        let symbols = String::from_utf8(output.stdout).unwrap();
        let mut compared = 0;
        for line in symbols.lines() {
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.len() < 8 || !fields[0].ends_with(':') {
                continue;
            }
            if fields[0].trim_end_matches(':').parse::<usize>().is_err() {
                continue;
            }
            compared += 1;
            if fields[6] == "UND" {
                let name = fields[7].split('@').next().unwrap();
                assert!(
                    !name.starts_with("cuCtxGetId") && !name.starts_with("cuGetProcAddress"),
                    "hard driver dependency: {name}"
                );
            }
        }
        assert!(compared > 0, "readelf compared no symbols");
    }

    fn capture(pid: u32, context: usize, id: c_ulonglong) -> ContextIdentity {
        ContextIdentity::capture_with(|| pid, || Ok(context), |_| Ok(id)).unwrap()
    }

    #[test]
    fn stable_identity_and_process_lifetime_key() {
        let first = capture(std::process::id(), 0x100, 17);
        let repeat = capture(std::process::id(), 0x100, 17);
        assert_eq!(first.key(), (std::process::id(), 17));
        assert_eq!(first.key(), repeat.key());
        first
            .validate_with(std::process::id, || Ok(0x100), |_| Ok(17))
            .unwrap();
        assert_ne!(
            first.key(),
            capture(std::process::id() + 1, 0x100, 17).key()
        );
    }

    #[test]
    fn recycled_pointer_does_not_identify_a_lifetime() {
        let first = capture(7, 0x100, 17);
        let next = capture(7, 0x100, 18);
        assert_eq!(HashSet::from([first.key(), next.key()]).len(), 2);
        assert!(matches!(
            first.validate_with(|| 7, || Ok(0x100), |_| Ok(18)),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn foreign_pid_rejects_before_current_context_or_resolver() {
        let inherited = capture(7, 0x100, 17);
        assert!(matches!(
            inherited.validate_with(
                || 8,
                || panic!("foreign PID must not call CUDA"),
                |_| panic!("foreign PID must not enter resolver or its lock")
            ),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn foreign_pid_rejects_before_resolver_even_with_matching_context_metadata() {
        let inherited = capture(7, 0x100, 17);
        assert!(matches!(
            inherited.validate_with(
                || 8,
                || Ok(0x100),
                |_| panic!("foreign PID must not enter resolver or its lock")
            ),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn null_current_context_is_unavailable_before_lookup() {
        assert!(matches!(
            ContextIdentity::capture_with(|| 7, || Ok(0), |_| panic!("null context lookup")),
            Err(Error::CudaUnavailable(_))
        ));
    }

    #[test]
    fn wrong_current_context_is_invalid_before_lookup() {
        assert!(matches!(
            capture(7, 0x100, 17).validate_with(
                || 7,
                || Ok(0x200),
                |_| panic!("wrong context lookup")
            ),
            Err(Error::InvalidArgument(_))
        ));
    }

    unsafe extern "C" fn constant_id(_: *mut c_void, output: *mut c_ulonglong) -> c_int {
        unsafe { *output = 91 };
        0
    }

    fn test_driver() -> DriverIdentity {
        let handle = unsafe { dlopen(ptr::null(), 2) };
        assert!(!handle.is_null());
        DriverIdentity {
            get_id: constant_id,
            _library: DriverLibrary(handle as usize),
        }
    }

    #[test]
    fn unavailable_resolution_is_typed_and_cached() {
        assert!(matches!(driver_result(801), Err(Error::Unsupported(_))));
        let resolver = Resolver::default();
        for _ in 0..3 {
            assert!(matches!(
                resolver.resolve(|| None),
                Err(Error::Unsupported(_))
            ));
        }
        assert!(matches!(
            resolver.resolve(|| panic!("unavailable capability must remain cached")),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            ContextIdentity::capture_with(
                || 7,
                || Ok(0x100),
                |context| { resolver.resolve(|| None)?.query(context) }
            ),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn concurrent_resolution_is_stable_for_available_and_missing_capability() {
        for available in [false, true] {
            let resolver = Resolver::default();
            let entered = AtomicUsize::new(0);
            let barrier = Barrier::new(8);
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| {
                        barrier.wait();
                        let result = resolver.resolve(|| {
                            entered.fetch_add(1, Ordering::SeqCst);
                            available.then(test_driver)
                        });
                        if available {
                            assert_eq!(result.unwrap().query(0x100).unwrap(), 91);
                        } else {
                            assert!(matches!(result, Err(Error::Unsupported(_))));
                        }
                    });
                }
            });
            assert_ne!(entered.load(Ordering::SeqCst), 0);
            let cached = resolver.resolve(|| panic!("resolved capability must remain cached"));
            assert_eq!(cached.is_ok(), available);
        }
    }

    #[test]
    fn driver_errors_keep_their_classes() {
        unsafe extern "C" fn failed(_: *mut c_void, _: *mut c_ulonglong) -> c_int {
            999
        }
        let mut driver = test_driver();
        driver.get_id = failed;
        assert!(matches!(driver.query(0x100), Err(Error::Cuda(_))));
        for code in [3, 4, 100, 700, 999] {
            assert!(matches!(driver_result(code), Err(Error::Cuda(_))));
        }
        for code in [1, 201, 709] {
            assert!(matches!(
                driver_result(code),
                Err(Error::InvalidArgument(_))
            ));
        }
        for result in [
            ContextIdentity::capture_with(|| 7, || Err(Error::Cuda("driver".into())), |_| Ok(17))
                .map(|_| ()),
            capture(7, 0x100, 17).validate_with(|| 7, || Ok(0x100), |ctx| driver.query(ctx)),
        ] {
            assert!(matches!(result, Err(Error::Cuda(_))));
        }
    }
}

#[cfg(test)]
mod runtime_tests {
    // On-demand tier via test-gpu.sh's exact context-identity selection.
    use super::super::context::{current_context_raw, set_current_context_for_test, with_context};
    use super::*;
    use std::ffi::c_uint;
    use std::ptr;

    extern "C" {
        fn cuInit(flags: c_uint) -> c_int;
        fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
        #[link_name = "cuCtxCreate_v2"]
        fn create(context: *mut *mut c_void, flags: c_uint, device: c_int) -> c_int;
        #[link_name = "cuCtxDestroy_v2"]
        fn destroy(context: *mut c_void) -> c_int;
    }

    struct Context(usize);

    impl Context {
        fn new(device: c_int) -> Self {
            let mut context = ptr::null_mut();
            assert_eq!(unsafe { create(&mut context, 0, device) }, 0);
            assert!(!context.is_null());
            Self(context as usize)
        }
    }

    impl Drop for Context {
        fn drop(&mut self) {
            assert_eq!(unsafe { destroy(self.0 as *mut c_void) }, 0);
        }
    }

    struct Restore(*mut c_void);

    impl Drop for Restore {
        fn drop(&mut self) {
            assert_eq!(unsafe { set_current_context_for_test(self.0) }, 0);
        }
    }

    #[test]
    #[ignore = "requires an admitted CUDA driver"]
    fn current_context_unavailability_uses_existing_authority() {
        assert!(matches!(
            super::super::context::current_context(),
            Err(Error::CudaUnavailable(_))
        ));
        assert!(matches!(
            ContextIdentity::capture(),
            Err(Error::CudaUnavailable(_))
        ));
        assert_eq!(unsafe { cuInit(0) }, 0);
        let mut original = ptr::null_mut();
        assert_eq!(unsafe { current_context_raw(&mut original) }, 0);
        let _restore = Restore(original);
        assert_eq!(unsafe { set_current_context_for_test(ptr::null_mut()) }, 0);
        assert!(matches!(
            ContextIdentity::capture(),
            Err(Error::CudaUnavailable(_))
        ));
    }

    // On-demand GPU tier; each worker explicitly establishes its current context.
    #[test]
    #[ignore = "requires an admitted CUDA device and cuCtxGetId capability"]
    fn real_context_lifetimes_and_restoration() {
        assert_eq!(unsafe { cuInit(0) }, 0);
        let mut original = ptr::null_mut();
        assert_eq!(unsafe { current_context_raw(&mut original) }, 0);
        let restore = Restore(original);
        let mut device = 0;
        assert_eq!(unsafe { cuDeviceGet(&mut device, 0) }, 0);
        let result = (|| -> Result<()> {
            let first = Context::new(device);
            let first_id = ContextIdentity::capture()?;
            assert_eq!(first_id.key().0, std::process::id());
            assert_eq!(first_id.key(), ContextIdentity::capture()?.key());
            first_id.validate()?;
            let second = Context::new(device);
            let second_id = ContextIdentity::capture()?;
            assert_ne!(first_id.key(), second_id.key());
            assert!(matches!(
                first_id.validate(),
                Err(Error::InvalidArgument(_))
            ));
            with_context(first.0, || {
                assert_eq!(first_id.key(), ContextIdentity::capture()?.key());
                first_id.validate()
            })?;
            second_id.validate()?;
            std::thread::scope(|scope| {
                for identity in [first_id, second_id] {
                    scope.spawn(move || {
                        with_context(identity.context, || {
                            assert_eq!(identity.key(), ContextIdentity::capture()?.key());
                            identity.validate()
                        })
                        .unwrap();
                        let mut current = ptr::null_mut();
                        assert_eq!(unsafe { current_context_raw(&mut current) }, 0);
                        assert!(current.is_null());
                    });
                }
            });
            drop(second);
            let mut keys = std::collections::HashSet::from([first_id.key(), second_id.key()]);
            for _ in 0..16 {
                let recreated = Context::new(device);
                let identity = ContextIdentity::capture()?;
                assert!(keys.insert(identity.key()), "driver lifetime ID reused");
                identity.validate()?;
                drop(recreated);
            }
            with_context(first.0, || first_id.validate())?;
            Ok(())
        })();
        drop(restore);
        let mut current = ptr::null_mut();
        assert_eq!(unsafe { current_context_raw(&mut current) }, 0);
        assert_eq!(current, original);
        match result {
            Ok(()) => (),
            Err(Error::Unsupported(reason)) => {
                use std::io::Write;
                writeln!(std::io::stderr(), "\nSKIP {reason}").expect("write identity skip reason");
                std::process::exit(77);
            }
            Err(error) => panic!("{error}"),
        }
    }
}
