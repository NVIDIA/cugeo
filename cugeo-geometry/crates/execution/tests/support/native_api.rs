// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `NativeApi`: the cugeo-geometry-cudf public DSO and its build-tree test-support
//! sibling, loaded from `CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO`, and one wrapper per
//! entry point the parity tests call.

use super::*;

#[cfg(test)]
#[path = "sdk_contract.rs"]
mod sdk_contract;

pub struct NativeApi {
    pub library: Library,
    pub public_library: Library,
}

impl NativeApi {
    pub fn load() -> Self {
        let path = env::var_os("CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO")
            .expect("native parity requires CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO");
        let path = PathBuf::from(path);
        Self::load_at(&path)
    }

    fn load_at(path: &std::path::Path) -> Self {
        let public_path = path
            .parent()
            .expect("test-support DSO path has no parent")
            .join("libcugeo_geometry_cudf.so");
        // SAFETY: the path names the test-support DSO of the cugeo-geometry-cudf build
        // tree, and `library` stays alive for every symbol lookup and call made
        // through this object.
        let library = unsafe { Library::new(path) }.unwrap_or_else(|error| {
            panic!(
                "failed to load native parity DSO {}: {error}",
                path.display()
            )
        });
        // SAFETY: the sibling is the public DSO from the same CMake build. It
        // remains loaded for the lifetime of every resolved function pointer.
        let public_library = unsafe { Library::new(&public_path) }.unwrap_or_else(|error| {
            panic!(
                "failed to load public native DSO {}: {error}",
                public_path.display()
            )
        });
        // SAFETY: the trusted public image's dependency scope supplies the SDK
        // scalar signature and a static NUL-terminated string; both handles
        // remain alive for every subsequent descriptor call.
        unsafe {
            let digest = public_library
                .get::<CugeoGeometryCudaContractDigest>(b"cugeo_geometry_cuda_contract_digest\0")
                .expect("public DSO dependency scope is missing the SDK contract scalar")(
            );
            assert!(!digest.is_null(), "SDK contract scalar is null");
            assert_eq!(
                CStr::from_ptr(digest).to_bytes_with_nul(),
                CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST
            );
        }
        let mut identity = CugeoGeometryCudfBuildIdentityInfo::new();
        let mut diagnostic = CugeoGeometryCudfDiagnostic::new();
        let status = unsafe {
            public_library
                .get::<CugeoGeometryCudfGetBuildIdentity>(
                    b"cugeo_geometry_cudf_get_build_identity\0",
                )
                .unwrap()(
                CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
                64,
                &mut identity,
                &mut diagnostic,
            )
        };
        assert_eq!(status, CUGEO_GEOMETRY_CUDF_SUCCESS);
        assert_eq!(
            identity.contract_digest,
            *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
        );
        let mut support_identity = CugeoGeometryCudfBuildIdentityInfo::new();
        let mut support_diagnostic = CugeoGeometryCudfDiagnostic::new();
        let status = unsafe {
            library
                .get::<CugeoGeometryCudfGetBuildIdentity>(
                    b"cugeo_geometry_cudf_get_build_identity\0",
                )
                .unwrap()(
                CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
                64,
                &mut support_identity,
                &mut support_diagnostic,
            )
        };
        assert_eq!(status, CUGEO_GEOMETRY_CUDF_SUCCESS);
        assert_eq!(
            support_identity.contract_digest,
            *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
        );
        Self {
            library,
            public_library,
        }
    }

    pub fn compile(
        &self,
        desc: &CugeoGeometryCudfProgramDesc,
        backend: &CugeoGeometryCudfDigest256,
        info: &mut CugeoGeometryCudfProgramInfo,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: backends/cudf/tests/test_support.h declares this signature. All
        // borrowed record storage and output objects remain live for the call.
        unsafe {
            let function = self
                .library
                .get::<CompileReport>(b"cugeo_geometry_cudf_test_program_compile_report\0")
                .expect("native parity DSO is missing its compile-report test symbol");
            function(desc, backend, info, diagnostic)
        }
    }

    pub fn validate_table(
        &self,
        desc: &CugeoGeometryCudfTableDesc,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: this build-tree-only function accepts the public
        // descriptor and performs the same metadata-only production preflight.
        unsafe {
            self.library
                .get::<TableValidate>(b"cugeo_geometry_cudf_test_table_validate\0")
                .expect("native parity DSO is missing table validation")(
                desc, diagnostic
            )
        }
    }

    pub fn validate_provider_spatial_table(
        &self,
        desc: &CugeoGeometryCudfProviderSpatialTableDesc,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: all descriptor records and metadata text remain live for the
        // call. Provider, owner, CUDA handle, and payload values remain opaque.
        unsafe {
            self.library
                .get::<ProviderSpatialTableValidate>(
                    b"cugeo_geometry_cudf_test_provider_spatial_table_validate\0",
                )
                .expect("native parity DSO is missing provider spatial validation")(
                desc, diagnostic,
            )
        }
    }

    pub fn create_external_owner(
        &self,
        desc: &CugeoGeometryCudfExternalOwnerDesc,
        owner: &mut *mut CugeoGeometryCudfExternalOwner,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the trusted public image declares this exact signature; all inputs
        // remain live for the call and the returned handle is released below.
        unsafe {
            self.public_library
                .get::<ExternalOwnerCreate>(b"cugeo_geometry_cudf_external_owner_create\0")
                .expect("public DSO is missing external-owner creation")(
                desc, owner, diagnostic
            )
        }
    }

    pub fn release_external_owner(&self, owner: *mut CugeoGeometryCudfExternalOwner) {
        // SAFETY: `owner` is the live handle returned by the paired create call.
        unsafe {
            self.public_library
                .get::<ExternalOwnerRelease>(b"cugeo_geometry_cudf_external_owner_release\0")
                .expect("public DSO is missing external-owner release")(owner)
        }
    }

    pub fn get_build_identity(
        &self,
        info: &mut CugeoGeometryCudfBuildIdentityInfo,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the trusted public image declares this exact signature and both
        // caller-owned outputs remain live for the duration of the call.
        unsafe {
            self.public_library
                .get::<GetBuildIdentity>(b"cugeo_geometry_cudf_get_build_identity\0")
                .expect("public DSO is missing build identity reporting")(
                CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
                64,
                info,
                diagnostic,
            )
        }
    }

    pub fn create_context(
        &self,
        desc: &CugeoGeometryCudfContextDesc,
        context: &mut *mut CugeoGeometryCudfContext,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the trusted public image declares this exact signature. Descriptor
        // strings and caller-owned outputs remain live throughout the call.
        unsafe {
            self.public_library
                .get::<ContextCreate>(b"cugeo_geometry_cudf_context_create\0")
                .expect("public DSO is missing context creation")(
                desc, context, diagnostic
            )
        }
    }

    pub fn order_cudf_producer(
        &self,
        context: *mut CugeoGeometryCudfContext,
        stream: u64,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: callers keep the context and stream live, or pass a null
        // context that the public boundary refuses before accessing CUDA.
        unsafe {
            self.public_library
                .get::<unsafe extern "C" fn(
                    *mut CugeoGeometryCudfContext,
                    u64,
                    *mut CugeoGeometryCudfDiagnostic,
                ) -> i32>(b"cugeo_geometry_cudf_context_order_cudf_producer\0")
                .expect("public DSO is missing producer handoff")(
                context, stream, diagnostic
            )
        }
    }

    pub fn context_info(
        &self,
        context: *mut CugeoGeometryCudfContext,
        info: &mut CugeoGeometryCudfContextInfo,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the live context and caller-owned outputs remain valid for
        // the complete synchronous call.
        unsafe {
            self.public_library
                .get::<ContextGetInfo>(b"cugeo_geometry_cudf_context_get_info\0")
                .expect("public DSO is missing context info")(context, info, diagnostic)
        }
    }

    #[cfg(feature = "cudf-request")]
    pub fn device_memory(
        &self,
        context: *mut CugeoGeometryCudfContext,
    ) -> CugeoGeometryCudfDeviceMemoryInfo {
        let mut info = CugeoGeometryCudfDeviceMemoryInfo {
            limit_bytes: u64::MAX,
            used_bytes: u64::MAX,
            peak_bytes: u64::MAX,
            available_bytes: u64::MAX,
            libcudf_temporaries_routed: u32::MAX,
            reservation_outcome: u32::MAX,
            reservation_requested_bytes: u64::MAX,
            reservation_target_bytes: u64::MAX,
            reserved: [u64::MAX; 4],
            ..CugeoGeometryCudfDeviceMemoryInfo::new()
        };
        let mut diag = diagnostic();
        // SAFETY: the live context and caller-owned outputs remain valid for
        // the complete synchronous call.
        let status = unsafe {
            self.public_library
                .get::<ContextGetDeviceMemory>(b"cugeo_geometry_cudf_context_get_device_memory\0")
                .expect("public DSO is missing context device memory")(
                context, &mut info, &mut diag,
            )
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "context device memory failed"
        );
        assert!(info.libcudf_temporaries_routed <= 1);
        info
    }

    pub fn borrow_cugeo_geometry_cuda(
        &self,
        context: *mut CugeoGeometryCudfContext,
        spatial: &mut *mut CugeoGeometryCudaContext,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the returned pointer is borrowed from the live public context
        // and remains valid until that context's final release.
        unsafe {
            self.public_library
                .get::<ContextBorrowCugeoGeometryCuda>(
                    b"cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda\0",
                )
                .expect("public DSO is missing CugeoGeometryCuda context borrowing")(
                context, spatial, diagnostic,
            )
        }
    }

    pub fn upload_geometry(
        &self,
        context: *mut CugeoGeometryCudaContext,
        desc: &CugeoGeometryCudaGeometryDesc,
        geometry: &mut *mut CugeoGeometryCudaGeometry,
        diagnostic: &mut CugeoGeometryCudaDiagnostic,
    ) -> i32 {
        // SAFETY: all descriptor spans remain live for the synchronous upload;
        // the child context is borrowed from the owning cugeo-geometry-cudf context.
        unsafe {
            self.public_library
                .get::<CugeoGeometryCudaGeometryUpload>(b"cugeo_geometry_cuda_geometry_upload\0")
                .expect("public DSO dependency scope is missing geometry upload")(
                context, desc, geometry, diagnostic,
            )
        }
    }

    pub fn spatial_memory_telemetry(
        &self,
        context: *mut CugeoGeometryCudaContext,
    ) -> CugeoGeometryCudaMemoryInfo {
        let mut output = CugeoGeometryCudaMemoryInfo::new();
        let mut diagnostic = CugeoGeometryCudaDiagnostic::new();
        // SAFETY: the borrowed child context and caller-owned output records
        // remain live for this synchronous public CugeoGeometryCuda observation.
        let status =
            unsafe {
                self.public_library
                    .get::<CugeoGeometryCudaContextGetMemoryInfo>(
                        b"cugeo_geometry_cuda_context_get_memory_info\0",
                    )
                    .expect(
                        "public DSO dependency scope is missing CugeoGeometryCuda memory telemetry",
                    )(context, &mut output, &mut diagnostic)
            };
        assert_eq!(status, 0, "CugeoGeometryCuda memory telemetry failed");
        assert_eq!(output.reserved, [0; 4]);
        output
    }

    pub fn release_geometry(&self, geometry: *mut CugeoGeometryCudaGeometry) {
        // SAFETY: each non-null provider geometry is released exactly once for
        // the caller reference; imported tables keep independent retains.
        unsafe {
            self.public_library
                .get::<CugeoGeometryCudaGeometryRelease>(b"cugeo_geometry_cuda_geometry_release\0")
                .expect("public DSO dependency scope is missing geometry release")(
                geometry
            )
        }
    }

    pub fn release_context(&self, context: *mut CugeoGeometryCudfContext) {
        // SAFETY: `context` is either null or a live handle returned by this
        // exact public DSO. The v1 release operation accepts null.
        unsafe {
            self.public_library
                .get::<ContextRelease>(b"cugeo_geometry_cudf_context_release\0")
                .expect("public DSO is missing context release")(context)
        }
    }

    pub fn compile_public(
        &self,
        symbol: &[u8],
        context: *mut CugeoGeometryCudfContext,
        desc: &CugeoGeometryCudfProgramDesc,
        program: &mut *mut CugeoGeometryCudfProgram,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: callers supply one of the two public program-compilation
        // symbol names. The descriptor and output storage remain live here.
        unsafe {
            self.public_library
                .get::<ProgramCompile>(symbol)
                .expect("public DSO is missing program compilation")(
                context, desc, program, diagnostic,
            )
        }
    }

    pub fn program_info(
        &self,
        program: *mut CugeoGeometryCudfProgram,
        info: &mut CugeoGeometryCudfProgramInfo,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the handle and caller-owned outputs remain live for the
        // complete synchronous call.
        unsafe {
            self.public_library
                .get::<ProgramGetInfo>(b"cugeo_geometry_cudf_program_get_info\0")
                .expect("public DSO is missing program info")(program, info, diagnostic)
        }
    }

    pub fn release_program(&self, program: *mut CugeoGeometryCudfProgram) {
        // SAFETY: `program` is either null or a live handle returned by this
        // exact public DSO. The v1 release operation accepts null.
        unsafe {
            self.public_library
                .get::<ProgramRelease>(b"cugeo_geometry_cudf_program_release\0")
                .expect("public DSO is missing program release")(program)
        }
    }

    pub fn import_table(
        &self,
        context: *mut CugeoGeometryCudfContext,
        desc: *const CugeoGeometryCudfTableDesc,
        table: *mut *mut CugeoGeometryCudfTable,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the trusted public image declares this exact signature. The caller
        // keeps each descriptor/output live for the complete synchronous call.
        unsafe {
            self.public_library
                .get::<TableImport>(b"cugeo_geometry_cudf_table_import\0")
                .expect("public DSO is missing ordinary table import")(
                context, desc, table, diagnostic,
            )
        }
    }

    pub fn import_provider_spatial_table(
        &self,
        context: *mut CugeoGeometryCudfContext,
        desc: *const CugeoGeometryCudfProviderSpatialTableDesc,
        table: *mut *mut CugeoGeometryCudfTable,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the trusted public image declares this exact signature. Null-context
        // boundary tests do not dereference the hostile descriptor pointer.
        unsafe {
            self.public_library
                .get::<ProviderSpatialTableImport>(
                    b"cugeo_geometry_cudf_table_import_provider_spatial\0",
                )
                .expect("public DSO is missing provider spatial table import")(
                context, desc, table, diagnostic,
            )
        }
    }

    pub fn retain_table(&self, table: *mut CugeoGeometryCudfTable) {
        // SAFETY: this test passes null, which is explicitly accepted by the
        // frozen retain operation and does not denote caller-owned storage.
        unsafe {
            self.public_library
                .get::<TableRetain>(b"cugeo_geometry_cudf_table_retain\0")
                .expect("public DSO is missing table retain")(table)
        }
    }

    pub fn release_table(&self, table: *mut CugeoGeometryCudfTable) {
        // SAFETY: this test passes null, which is explicitly accepted by the
        // frozen release operation and does not denote caller-owned storage.
        unsafe {
            self.public_library
                .get::<TableRelease>(b"cugeo_geometry_cudf_table_release\0")
                .expect("public DSO is missing table release")(table)
        }
    }

    pub fn execute(
        &self,
        context: *mut CugeoGeometryCudfContext,
        program: *mut CugeoGeometryCudfProgram,
        desc: &CugeoGeometryCudfExecuteDesc,
        result: &mut *mut CugeoGeometryCudfResult,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: all descriptors and outputs remain live during the call, and
        // the handles were created by this exact public DSO.
        unsafe {
            self.public_library
                .get::<Execute>(b"cugeo_geometry_cudf_execute\0")
                .expect("public DSO is missing execute")(
                context, program, desc, result, diagnostic
            )
        }
    }

    #[cfg_attr(not(feature = "cudf-request"), allow(dead_code))]
    pub fn execute_fail_stage_spatial_call(
        &self,
        context: *mut CugeoGeometryCudfContext,
        program: *mut CugeoGeometryCudfProgram,
        desc: &CugeoGeometryCudfExecuteDesc,
        fail_call: u64,
        calls_reached: &mut u64,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the uninstalled support DSO shares the exact private runtime
        // implementation with its sibling public DSO. The caller keeps every
        // handle and descriptor live through this synchronous injected execute.
        unsafe {
            self.library
                .get::<ExecuteFailStageSpatialCall>(
                    b"cugeo_geometry_cudf_test_execute_fail_stage_spatial_call\0",
                )
                .expect("test-support DSO is missing stage spatial-call failure injection")(
                context,
                program,
                desc,
                fail_call,
                calls_reached,
                diagnostic,
            )
        }
    }

    pub fn execute_fail_result_state_once(
        &self,
        context: *mut CugeoGeometryCudfContext,
        program: *mut CugeoGeometryCudfProgram,
        desc: &CugeoGeometryCudfExecuteDesc,
        failure_stage: u32,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the uninstalled support DSO shares the exact private runtime
        // implementation with its sibling public DSO. The caller keeps every
        // handle and descriptor live through this synchronous injected execute.
        unsafe {
            self.library
                .get::<ExecuteFailResultStateOnce>(
                    b"cugeo_geometry_cudf_test_execute_fail_result_state_once\0",
                )
                .expect("test-support DSO is missing result-state failure injection")(
                context,
                program,
                desc,
                failure_stage,
                diagnostic,
            )
        }
    }

    pub fn result_info(
        &self,
        result: *mut CugeoGeometryCudfResult,
        info: &mut CugeoGeometryCudfResultInfo,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the live result and caller-owned outputs remain valid for the
        // complete synchronous call.
        unsafe {
            self.public_library
                .get::<ResultGetInfo>(b"cugeo_geometry_cudf_result_get_info\0")
                .expect("public DSO is missing result info")(result, info, diagnostic)
        }
    }

    pub fn result_to_host(
        &self,
        result: *mut CugeoGeometryCudfResult,
        output: &mut CugeoGeometryCudfMutableHostTableDesc,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: every output descriptor and buffer remains live and writable
        // until the synchronous host export returns.
        unsafe {
            self.public_library
                .get::<ResultToHost>(b"cugeo_geometry_cudf_result_to_host\0")
                .expect("public DSO is missing host result export")(
                result, output, diagnostic
            )
        }
    }

    /// `cugeo_geometry_cudf_result_to_host` through the test-support DSO's failure injection
    /// `symbol` (a NUL-terminated `cugeo_geometry_cudf_test_result_to_host_fail_*` name),
    /// which fails one step of the host export once.
    pub fn result_to_host_fail(
        &self,
        symbol: &[u8],
        result: *mut CugeoGeometryCudfResult,
        output: &mut CugeoGeometryCudfMutableHostTableDesc,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: every injection has `cugeo_geometry_cudf_result_to_host`'s signature
        // (backends/cudf/tests/test_support.h) and shares the exact
        // private result implementation. All caller output spans remain live
        // for the synchronous call.
        unsafe {
            self.library
                .get::<ResultToHost>(symbol)
                .unwrap_or_else(|_| {
                    panic!(
                        "test-support DSO is missing {}",
                        String::from_utf8_lossy(symbol.strip_suffix(b"\0").unwrap_or(symbol))
                    )
                })(result, output, diagnostic)
        }
    }

    pub fn borrow_result_cuda(
        &self,
        result: *mut CugeoGeometryCudfResult,
        consumer: &CugeoGeometryCudfCudaConsumer,
        view: &mut CugeoGeometryCudfTableView,
        lease: &mut *mut CugeoGeometryCudfResultLease,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the live result and consumer remain valid for the call. The
        // returned view is used only while the returned lease remains live.
        unsafe {
            self.public_library
                .get::<ResultBorrowCuda>(b"cugeo_geometry_cudf_result_borrow_cuda\0")
                .expect("public DSO is missing CUDA result borrow")(
                result, consumer, view, lease, diagnostic,
            )
        }
    }

    pub fn export_result_arrow_schema(
        &self,
        result: *mut CugeoGeometryCudfResult,
        schema: &mut ArrowSchema,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the retained result and writable output remain live.
        unsafe {
            self.public_library
                .get::<ResultExportArrowSchema>(b"cugeo_geometry_cudf_result_export_arrow_schema\0")
                .expect("public DSO is missing metadata schema export")(
                result,
                std::ptr::null(),
                schema,
                diagnostic,
            )
        }
    }

    pub fn release_result_lease(
        &self,
        lease: *mut CugeoGeometryCudfResultLease,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: `lease` is the live handle returned by the paired CUDA borrow
        // and this test makes exactly one serialized successful release call.
        unsafe {
            self.public_library
                .get::<ResultLeaseRelease>(b"cugeo_geometry_cudf_result_lease_release\0")
                .expect("public DSO is missing CUDA result lease release")(
                lease, diagnostic
            )
        }
    }

    pub fn release_result_lease_fail_once(
        &self,
        lease: *mut CugeoGeometryCudfResultLease,
        failure_stage: u32,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the uninstalled support DSO is built from the same private
        // lease implementation as the sibling public DSO. It injects one
        // serialized driver-boundary failure and deliberately leaves the
        // handle valid for retry through `cugeo_geometry_cudf_result_lease_release`.
        unsafe {
            self.library
                .get::<ResultLeaseReleaseFailOnce>(
                    b"cugeo_geometry_cudf_test_result_lease_release_fail_once\0",
                )
                .expect("test-support DSO is missing lease failure injection")(
                lease,
                failure_stage,
                diagnostic,
            )
        }
    }

    pub fn export_result_arrow_device(
        &self,
        result: *mut CugeoGeometryCudfResult,
        consumer: &CugeoGeometryCudfCudaConsumer,
        schema: &mut ArrowSchema,
        array: &mut ArrowDeviceArray,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: all inputs and independent caller-owned Arrow roots remain
        // live for the call and are released through their returned callbacks.
        unsafe {
            self.public_library
                .get::<ResultExportArrowDevice>(b"cugeo_geometry_cudf_result_export_arrow_device\0")
                .expect("public DSO is missing Arrow Device export")(
                result,
                consumer,
                std::ptr::null(),
                schema,
                array,
                diagnostic,
            )
        }
    }

    pub fn export_result_arrow_device_fail_retirement_once(
        &self,
        result: *mut CugeoGeometryCudfResult,
        consumer: &CugeoGeometryCudfCudaConsumer,
        failure_stage: u32,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the uninstalled support DSO shares the exact private Arrow
        // export implementation. It owns and releases local roots while one
        // selected void-callback retirement boundary fails.
        unsafe {
            self.library
                .get::<ResultExportArrowDeviceFailRetirementOnce>(
                    b"cugeo_geometry_cudf_test_result_export_arrow_device_fail_retirement_once\0",
                )
                .expect("test-support DSO is missing Arrow retirement failure injection")(
                result,
                consumer,
                failure_stage,
                diagnostic,
            )
        }
    }

    pub fn export_result_arrow_device_function(&self) -> ResultExportArrowDevice {
        // SAFETY: `self` keeps the public DSO loaded until every scoped worker
        // has joined, after which nothing calls the copied function pointer.
        unsafe {
            *self
                .public_library
                .get::<ResultExportArrowDevice>(b"cugeo_geometry_cudf_result_export_arrow_device\0")
                .expect("public DSO is missing Arrow Device export")
        }
    }

    pub fn consume_arrow_device_with_cudf(
        &self,
        schema: &ArrowSchema,
        array: &ArrowDeviceArray,
        consumer_stream: usize,
        output: &mut CugeoGeometryCudfMutableHostTableDesc,
        diagnostic: &mut CugeoGeometryCudfDiagnostic,
    ) -> i32 {
        // SAFETY: the uninstalled support DSO imports the two live roots through
        // libcudf's public Arrow C Device consumer. It does not take ownership;
        // the caller keeps both roots live through the synchronous host copies.
        unsafe {
            self.library
                .get::<CudfConsumeArrowDevice>(
                    b"cugeo_geometry_cudf_test_cudf_consume_arrow_device\0",
                )
                .expect("test-support DSO is missing libcudf Arrow consumer")(
                schema,
                array,
                consumer_stream as u64,
                output,
                diagnostic,
            )
        }
    }

    pub fn context_memory_telemetry(
        &self,
        context: *mut CugeoGeometryCudfContext,
    ) -> CugeoGeometryCudfTestContextMemoryTelemetry {
        let mut output = CugeoGeometryCudfTestContextMemoryTelemetry::output();
        let mut diag = diagnostic();
        // SAFETY: the build-tree-only support DSO shares the context
        // implementation with its sibling public DSO. The live context and
        // caller-owned output remain valid for the synchronous snapshot.
        let status = unsafe {
            self.library
                .get::<ContextMemoryTelemetry>(
                    b"cugeo_geometry_cudf_test_context_memory_telemetry\0",
                )
                .expect("test-support DSO is missing context memory telemetry")(
                context,
                &mut output,
                &mut diag,
            )
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "context memory telemetry failed"
        );
        assert_eq!(output.reserved, [0; 4]);
        output
    }

    #[cfg(feature = "cudf-request")]
    pub fn result_memory_telemetry(
        &self,
        result: *mut CugeoGeometryCudfResult,
    ) -> CugeoGeometryCudfTestResultMemoryTelemetry {
        let mut output = CugeoGeometryCudfTestResultMemoryTelemetry::output();
        let mut diag = diagnostic();
        // SAFETY: the build-tree-only support DSO and public DSO are one exact
        // build. The result and caller-owned output remain live for the call.
        let status = unsafe {
            self.library
                .get::<ResultMemoryTelemetry>(b"cugeo_geometry_cudf_test_result_memory_telemetry\0")
                .expect("test-support DSO is missing result memory telemetry")(
                result,
                &mut output,
                &mut diag,
            )
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "result memory telemetry failed"
        );
        assert_eq!(output.reserved, [0; 2]);
        output
    }

    pub fn capture_pinned_resource(&self) {
        let mut diag = diagnostic();
        // SAFETY: the build-tree-only call synchronously captures libcudf's
        // process-global pinned-resource reference before native context work.
        let status = unsafe {
            self.library
                .get::<PinnedResourceObserver>(
                    b"cugeo_geometry_cudf_test_pinned_resource_capture\0",
                )
                .expect("test-support DSO is missing pinned-resource capture")(&mut diag)
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "pinned-resource capture failed"
        );
    }

    pub fn verify_pinned_resource(&self) {
        let mut diag = diagnostic();
        // SAFETY: the build-tree-only call compares libcudf's current process
        // pinned-resource reference with the earlier capture synchronously.
        let status = unsafe {
            self.library
                .get::<PinnedResourceObserver>(b"cugeo_geometry_cudf_test_pinned_resource_verify\0")
                .expect("test-support DSO is missing pinned-resource verification")(
                &mut diag
            )
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "native execution replaced libcudf's process pinned resource"
        );
    }

    pub fn create_current_resource_observer(&self, stream: usize) -> *mut c_void {
        let mut output = ptr::null_mut();
        let mut diag = diagnostic();
        // SAFETY: `stream` belongs to the exact live context, and the returned
        // build-tree-only handle is retained until its paired release below.
        let status = unsafe {
            self.library
                .get::<CurrentResourceObserverCreate>(
                    b"cugeo_geometry_cudf_test_current_resource_observer_create\0",
                )
                .expect("test-support DSO is missing current-resource observer creation")(
                stream as u64,
                &mut output,
                &mut diag,
            )
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "current-resource observer creation failed"
        );
        assert!(!output.is_null());
        output
    }

    pub fn current_resource_telemetry(
        &self,
        observer: *mut c_void,
    ) -> CugeoGeometryCudfTestCurrentResourceTelemetry {
        let mut output = CugeoGeometryCudfTestCurrentResourceTelemetry::output();
        let mut diag = diagnostic();
        // SAFETY: `observer` is live and remains owned by this test. The
        // support DSO enters the observer stream's exact CUDA context.
        let status = unsafe {
            self.library
                .get::<CurrentResourceObserverTelemetry>(
                    b"cugeo_geometry_cudf_test_current_resource_observer_telemetry\0",
                )
                .expect("test-support DSO is missing current-resource telemetry")(
                observer,
                &mut output,
                &mut diag,
            )
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "current-resource telemetry failed"
        );
        assert_eq!(output.reserved, [0; 4]);
        output
    }

    pub fn release_current_resource_observer(
        &self,
        observer: *mut c_void,
    ) -> CugeoGeometryCudfTestCurrentResourceTelemetry {
        let mut output = CugeoGeometryCudfTestCurrentResourceTelemetry::output();
        let mut diag = diagnostic();
        // SAFETY: this is the only release of the live observer. The support
        // DSO validates and frees its sentinel and restores the prior resource.
        let status = unsafe {
            self.library
                .get::<CurrentResourceObserverRelease>(
                    b"cugeo_geometry_cudf_test_current_resource_observer_release\0",
                )
                .expect("test-support DSO is missing current-resource observer release")(
                observer,
                &mut output,
                &mut diag,
            )
        };
        assert_eq!(
            status, CUGEO_GEOMETRY_CUDF_SUCCESS,
            "current-resource observer release failed"
        );
        assert_eq!(output.reserved, [0; 4]);
        output
    }

    pub fn release_result(&self, result: *mut CugeoGeometryCudfResult) {
        // SAFETY: `result` is either null or a live handle returned by this
        // exact public DSO. The v1 release operation accepts null.
        unsafe {
            self.public_library
                .get::<ResultRelease>(b"cugeo_geometry_cudf_result_release\0")
                .expect("public DSO is missing result release")(result)
        }
    }

    #[cfg(feature = "cudf-request")]
    pub fn retain_result(&self, result: *mut CugeoGeometryCudfResult) {
        // SAFETY: `result` is either null or a live handle returned by this
        // exact public DSO. The v1 retain operation accepts null.
        unsafe {
            self.public_library
                .get::<ResultRetain>(b"cugeo_geometry_cudf_result_retain\0")
                .expect("public DSO is missing result retain")(result)
        }
    }
}
