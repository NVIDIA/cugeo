// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use cugeo_geometry_cuda::raw as sdk;
use cugeo_geometry_execution::failure::RefusalClass;
use std::fmt::Write as _;

fn bytes(value: &[u8]) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: value.as_ptr(),
        size: value.len() as u64,
    }
}

fn download(
    cuda: &CudaDriver,
    context: &CugeoGeometryCudfContextInfo,
    source: *const c_void,
    size: usize,
) -> Vec<u8> {
    let mut host = vec![0; size];
    if size != 0 {
        cuda.copy_to_host_async(
            context.cuda_context,
            context.execution_stream,
            host.as_mut_ptr().cast(),
            source,
            size,
        );
        // SAFETY: the context and stream are live; host storage survives this wait.
        let status = cuda.with_current(context.cuda_context, || unsafe {
            cuda.library
                .get::<CuStreamSynchronize>(b"cuStreamSynchronize\0")
                .unwrap()(context.execution_stream)
        });
        assert_eq!(status, 0);
    }
    host
}

fn hex(value: &[u8]) -> String {
    let mut text = String::with_capacity(value.len() * 2);
    for byte in value {
        write!(text, "{byte:02x}").unwrap();
    }
    text
}

fn assert_present(
    cuda: &CudaDriver,
    context: &CugeoGeometryCudfContextInfo,
    field: &CugeoGeometryCudfTableCudaColumnView,
) {
    if field.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID {
        assert_eq!(
            field.validity.encoding,
            CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0
        );
        let bit = field.validity.bit_offset;
        let mask = download(
            cuda,
            context,
            field.validity.data.cast(),
            (bit / 8 + 1) as usize,
        );
        assert_ne!(mask[(bit / 8) as usize] & (1 << (bit % 8)), 0);
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run the cugeo-geometry-cudf public-DSO ctest"]
fn native_live_flatgeobuf_crs_binding() {
    let native = NativeApi::load();
    let cuda = CudaDriver::load();
    let identity = sdk_identity(&native);
    let mut diag = diagnostic();
    let mut build = CugeoGeometryCudfBuildIdentityInfo::new();
    assert_eq!(
        native.get_build_identity(&mut build, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let desc = CugeoGeometryCudfContextDesc {
        device_ordinal: 0,
        pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE,
        process_id: u64::from(std::process::id()),
        maximum_rows: 16,
        input_device_bytes: 16 << 20,
        spatial_device_bytes: 16 << 20,
        export_device_bytes: 16 << 20,
        composite_device_bytes: 48 << 20,
        spatial_provider: bytes(&identity.provider),
        spatial_profile: bytes(&identity.profile),
        spatial_qualification_digest: identity.qualification,
        complete_backend_digest: build.complete_backend_digest,
        ..CugeoGeometryCudfContextDesc::new()
    };
    let mut context = ptr::null_mut();
    assert_eq!(
        native.create_context(&desc, &mut context, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let mut context_info = CugeoGeometryCudfContextInfo::new();
    assert_eq!(
        native.context_info(context, &mut context_info, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/flatgeobuf/crs");
    let cases = std::fs::read_to_string(directory.join("cases.tsv")).unwrap();
    let mut checked = 0;
    for line in cases.lines() {
        let case: Vec<_> = line.split('\t').collect();
        assert_eq!(case.len(), 7);
        let declared: i32 = case[2].parse().unwrap();
        let source_srid: i32 = case[1].parse().unwrap();
        let path = directory.join(case[0]);
        let path = path.to_str().unwrap();
        let descriptor = CugeoGeometryCudfFlatGeobufSourceDesc {
            path: bytes(path.as_bytes()),
            ..CugeoGeometryCudfFlatGeobufSourceDesc::new()
        };
        let columns = [bytes(b"id"), bytes(b"payload")];
        let projection = CugeoGeometryCudfParquetProjection {
            columns: columns.as_ptr(),
            column_count: columns.len() as u64,
            ..CugeoGeometryCudfParquetProjection::new()
        };
        let geometry_identity = sdk::GeometryIdentity {
            hi: 1,
            lo: checked + 1,
            assurance_hi: 0,
            assurance_lo: 0,
            assurance: sdk::ASSURANCE_MISSING,
            srid: declared,
            srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
        };
        let mut geometry_info = sdk::GeometryInfo::new();
        let mut source = ptr::null_mut();
        let mut table = ptr::dangling_mut::<CugeoGeometryCudfTable>();
        let mut geometry = ptr::dangling_mut::<c_void>();
        // SAFETY: generated ABI records and their backing bytes stay live for
        // these blocking calls; handles are used only by their originating DSO.
        let status = unsafe {
            let open = native
                .public_library
                .get::<unsafe extern "C" fn(
                    *mut CugeoGeometryCudfContext,
                    *const CugeoGeometryCudfFlatGeobufSourceDesc,
                    *mut *mut CugeoGeometryCudfFlatGeobufSource,
                    *mut CugeoGeometryCudfDiagnostic,
                ) -> i32>(b"cugeo_geometry_cudf_flatgeobuf_source_open\0")
                .unwrap();
            assert_eq!(
                open(context, &descriptor, &mut source, &mut diag),
                CUGEO_GEOMETRY_CUDF_SUCCESS
            );
            let get_info = native
                .public_library
                .get::<unsafe extern "C" fn(
                    *mut CugeoGeometryCudfFlatGeobufSource,
                    *mut CugeoGeometryCudfFlatGeobufSourceInfo,
                    *mut CugeoGeometryCudfDiagnostic,
                ) -> i32>(b"cugeo_geometry_cudf_flatgeobuf_source_get_info\0")
                .unwrap();
            let mut info = CugeoGeometryCudfFlatGeobufSourceInfo::new();
            assert_eq!(
                get_info(source, &mut info, &mut diag),
                CUGEO_GEOMETRY_CUDF_SUCCESS
            );
            assert_eq!(info.srid, source_srid);
            let column_info = native
                .public_library
                .get::<unsafe extern "C" fn(
                    *mut CugeoGeometryCudfFlatGeobufSource,
                    u64,
                    *mut CugeoGeometryCudfParquetColumnInfo,
                    *mut CugeoGeometryCudfDiagnostic,
                ) -> i32>(b"cugeo_geometry_cudf_flatgeobuf_source_get_column_info\0")
                .unwrap();
            let mut column = CugeoGeometryCudfParquetColumnInfo::new();
            assert_eq!(
                column_info(source, info.column_count - 1, &mut column, &mut diag),
                CUGEO_GEOMETRY_CUDF_SUCCESS
            );
            assert_eq!(column.geometry_srid, source_srid.max(0));
            let read = native
                .public_library
                .get::<unsafe extern "C" fn(
                    *mut CugeoGeometryCudfFlatGeobufSource,
                    *const CugeoGeometryCudfParquetProjection,
                    *const CugeoGeometryCudfFlatGeobufSelection,
                    u32,
                    u32,
                    *const sdk::GeometryIdentity,
                    u32,
                    *mut c_void,
                    *mut *mut CugeoGeometryCudfTable,
                    *mut *mut c_void,
                    *mut sdk::GeometryInfo,
                    *mut CugeoGeometryCudfDiagnostic,
                ) -> i32>(b"cugeo_geometry_cudf_flatgeobuf_source_read\0")
                .unwrap();
            let status = read(
                source,
                &projection,
                ptr::null(),
                sdk::POINT,
                0,
                &geometry_identity,
                0,
                ptr::null_mut(),
                &mut table,
                &mut geometry,
                &mut geometry_info,
                &mut diag,
            );
            native
                .public_library
                .get::<unsafe extern "C" fn(*mut CugeoGeometryCudfFlatGeobufSource)>(
                    b"cugeo_geometry_cudf_flatgeobuf_source_release\0",
                )
                .unwrap()(source);
            status
        };
        assert_eq!(diag.status, status);
        assert_eq!(diag.reason, CUGEO_GEOMETRY_CUDF_REASON_NONE);
        assert!(!cugeo_geometry_cudf_status_exhausts_resources(status));
        assert!(!cugeo_geometry_cudf_status_exhausts_host_memory(status));
        if case[3] != "success" {
            let (expected, class, sqlstate) = match case[3] {
                "unresolved" => (
                    CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                    Some(RefusalClass::MissingCapability),
                    "0A000",
                ),
                "contradiction" => (CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, None, "22023"),
                other => panic!("unknown CRS outcome {other}"),
            };
            assert_eq!(status, expected, "{} declared {declared}", case[0]);
            assert_eq!(RefusalClass::of_native_status(status), class);
            assert_eq!(cugeo_geometry_cudf_status_sqlstate(status), Some(sqlstate));
            assert!(table.is_null() && geometry.is_null());
        } else {
            assert_eq!(status, CUGEO_GEOMETRY_CUDF_SUCCESS);
            assert!(!table.is_null() && !geometry.is_null());
            assert_eq!(geometry_info.identity.srid, declared);
            // SAFETY: the successful read owns these handles; the source may
            // already be released. Borrowed columns live until table release.
            unsafe {
                let borrow = native
                    .public_library
                    .get::<unsafe extern "C" fn(
                        *mut CugeoGeometryCudfTable,
                        u64,
                        *mut CugeoGeometryCudfTableCudaColumnView,
                        *mut CugeoGeometryCudfDiagnostic,
                    ) -> i32>(b"cugeo_geometry_cudf_table_borrow_column_cuda\0")
                    .unwrap();
                let mut id = CugeoGeometryCudfTableCudaColumnView::new();
                assert_eq!(
                    borrow(table, 0, &mut id, &mut diag),
                    CUGEO_GEOMETRY_CUDF_SUCCESS
                );
                assert_eq!(id.row_count, 1);
                assert_eq!(id.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_INT32);
                assert_present(&cuda, &context_info, &id);
                let value = download(&cuda, &context_info, id.values, 4);
                assert_eq!(
                    i32::from_le_bytes(value.try_into().unwrap()).to_string(),
                    case[5]
                );
                let mut payload = CugeoGeometryCudfTableCudaColumnView::new();
                payload.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
                assert_eq!(
                    borrow(table, 1, &mut payload, &mut diag),
                    CUGEO_GEOMETRY_CUDF_SUCCESS
                );
                assert_eq!(payload.row_count, 1);
                assert_eq!(payload.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
                assert_present(&cuda, &context_info, &payload);
                let offsets = download(
                    &cuda,
                    &context_info,
                    payload.offsets.cast(),
                    2 * payload.offset_width as usize,
                );
                let offset = |row: usize| -> usize {
                    if payload.offset_width == 4 {
                        i32::from_le_bytes(offsets[row * 4..row * 4 + 4].try_into().unwrap())
                            .try_into()
                            .unwrap()
                    } else {
                        assert_eq!(payload.offset_width, 8);
                        i64::from_le_bytes(offsets[row * 8..row * 8 + 8].try_into().unwrap())
                            .try_into()
                            .unwrap()
                    }
                };
                let chars = download(&cuda, &context_info, payload.chars.cast(), offset(1));
                assert_eq!(hex(&chars[offset(0)..offset(1)]), case[6]);
                native.release_table(table);
                let mut spatial = ptr::null_mut();
                assert_eq!(
                    native.borrow_cugeo_geometry_cuda(context, &mut spatial, &mut diag),
                    CUGEO_GEOMETRY_CUDF_SUCCESS
                );
                let export = native
                    .public_library
                    .get::<unsafe extern "C" fn(
                        sdk::Handle,
                        sdk::Handle,
                        *const sdk::CudaGeometryExportDesc,
                        *mut sdk::ArrowSchema,
                        *mut sdk::ArrowDeviceArray,
                        *mut sdk::GeometryExportInfo,
                        *mut sdk::Stats,
                        *mut sdk::Diagnostic,
                    ) -> i32>(
                        b"cugeo_geometry_cuda_geometry_export_arrow_device\0"
                    )
                    .unwrap();
                let descriptor = sdk::CudaGeometryExportDesc {
                    encoding: sdk::GEOMETRY_EXPORT_WKB,
                    flags: sdk::GEOMETRY_EXPORT_EWKB,
                    row_count: geometry_info.rows,
                    ..sdk::CudaGeometryExportDesc::new()
                };
                let mut schema = sdk::ArrowSchema::default();
                let mut array = sdk::ArrowDeviceArray::default();
                let mut sdk_diag = sdk::Diagnostic::new();
                assert_eq!(
                    export(
                        spatial.cast(),
                        geometry,
                        &descriptor,
                        &mut schema,
                        &mut array,
                        ptr::null_mut(),
                        ptr::null_mut(),
                        &mut sdk_diag
                    ),
                    sdk::SUCCESS
                );
                native
                    .public_library
                    .get::<unsafe extern "C" fn(*mut c_void)>(
                        b"cugeo_geometry_cudf_spatial_geometry_release\0",
                    )
                    .unwrap()(geometry);
                assert_eq!((array.array.length, array.array.null_count), (1, 0));
                let offsets = download(&cuda, &context_info, *array.array.buffers.add(1), 16);
                assert_eq!(i64::from_le_bytes(offsets[..8].try_into().unwrap()), 0);
                let end: usize = i64::from_le_bytes(offsets[8..].try_into().unwrap())
                    .try_into()
                    .unwrap();
                let wkb = download(&cuda, &context_info, *array.array.buffers.add(2), end);
                assert_eq!(hex(&wkb), case[4]);
                array.array.release.unwrap()(&mut array.array);
                schema.release.unwrap()(&mut schema);
            }
        }
        checked += 1;
    }
    assert_ne!(checked, 0);
    native.release_context(context);
}
