// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

type GetBuildIdentity = crate::data::c_abi::CugeoGeometryCudfGetBuildIdentity;
type PinnedHostStagingGet = unsafe extern "C" fn(
    *mut CugeoGeometryCudfPinnedHostStagingInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type PinnedHostPoolSizeSet = unsafe extern "C" fn(u64, *mut CugeoGeometryCudfDiagnostic) -> i32;
type DeviceReservePolicySet = unsafe extern "C" fn(u32, *mut CugeoGeometryCudfDiagnostic) -> i32;
type DeviceReserveRelease =
    unsafe extern "C" fn(i32, *mut u64, *mut CugeoGeometryCudfDiagnostic) -> i32;
type IoPinnedCacheTrim =
    unsafe extern "C" fn(i32, *mut u64, *mut CugeoGeometryCudfDiagnostic) -> i32;
type DeviceReserveGet =
    unsafe extern "C" fn(i32, *mut u64, *mut CugeoGeometryCudfDiagnostic) -> i32;
type DeviceFreeGet = unsafe extern "C" fn(i32, *mut u64, *mut CugeoGeometryCudfDiagnostic) -> i32;
type ContextCreate = unsafe extern "C" fn(
    *const CugeoGeometryCudfContextDesc,
    *mut *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ContextGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfContextInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ContextBindInputStream = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    u32,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ContextOrderCudfProducer = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    u64,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ContextGetDeviceMemory = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfDeviceMemoryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type DeviceReserveGrow = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    u64,
    *mut CugeoGeometryCudfDeviceReservation,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ContextRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfContext);
type ProgramCompile = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const crate::data::c_abi::CugeoGeometryCudfProgramDesc,
    *mut *mut CugeoGeometryCudfProgram,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ProgramGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfProgram,
    *mut CugeoGeometryCudfProgramInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ProgramRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfProgram);
type ProgramRetain = unsafe extern "C" fn(*mut CugeoGeometryCudfProgram);
type TableCreateAliasOwner = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    *mut *mut CugeoGeometryCudfExternalOwner,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ExternalOwnerRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfExternalOwner);
type ExternalOwnerCreate = unsafe extern "C" fn(
    *const crate::data::c_abi::CugeoGeometryCudfExternalOwnerDesc,
    *mut *mut CugeoGeometryCudfExternalOwner,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableImportArrow = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const crate::data::c_abi::CugeoGeometryCudfArrowTableImportDesc,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableImportArrowBegin = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const crate::data::c_abi::CugeoGeometryCudfArrowImportBeginDesc,
    *mut *mut crate::data::c_abi::CugeoGeometryCudfArrowImport,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableImportArrowAppend = unsafe extern "C" fn(
    *mut crate::data::c_abi::CugeoGeometryCudfArrowImport,
    *const c_void,
    *const CugeoGeometryCudfCudaAccess,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableImportArrowFinish = unsafe extern "C" fn(
    *mut crate::data::c_abi::CugeoGeometryCudfArrowImport,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ArrowImportRelease =
    unsafe extern "C" fn(*mut crate::data::c_abi::CugeoGeometryCudfArrowImport);
type TableSelectSourceColumns = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    *const u64,
    u64,
    *const CugeoGeometryCudfParquetRowRange,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableSelectSourceColumnsZeroRows = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    *const u64,
    u64,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableGetSourceColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableGetSourceGeometry = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    u64,
    *mut CugeoGeometryCudfSourceGeometryInfo,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudaCudaWkbDecodeReport,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub(super) type TableImport = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfTableDesc,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
pub(super) type ProviderSpatialTableImport = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfProviderSpatialTableDesc,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfParquetSourceDesc,
    *mut *mut CugeoGeometryCudfParquetSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceRetain = unsafe extern "C" fn(*mut CugeoGeometryCudfParquetSource);
type ParquetSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfParquetSource);
type PreparedGeometryCreate = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const crate::data::c_abi::CugeoGeometryCudfPreparedGeometryDesc,
    *mut *mut crate::data::c_abi::CugeoGeometryCudfPreparedGeometry,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type PreparedGeometryRelease =
    unsafe extern "C" fn(*mut crate::data::c_abi::CugeoGeometryCudfPreparedGeometry);
type PreparedGeometryGetInfo = unsafe extern "C" fn(
    *mut crate::data::c_abi::CugeoGeometryCudfPreparedGeometry,
    *mut crate::data::c_abi::CugeoGeometryCudfPreparedGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type PreparedGeometryCheckSource = unsafe extern "C" fn(
    *mut crate::data::c_abi::CugeoGeometryCudfPreparedGeometry,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type PreparedGeometryEvictIndex = unsafe extern "C" fn(
    *mut crate::data::c_abi::CugeoGeometryCudfPreparedGeometry,
    *mut u64,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfParquetSource,
    *mut CugeoGeometryCudfParquetSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceGetFileStamp = unsafe extern "C" fn(
    *mut CugeoGeometryCudfParquetSource,
    u64,
    *mut crate::data::c_abi::CugeoGeometryCudfFileStamp,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfParquetSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfParquetSource,
    *const CugeoGeometryCudfParquetProjection,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceReadFiltered = unsafe extern "C" fn(
    *mut CugeoGeometryCudfParquetSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfParquetRowFilter,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfParquetFilteredReadInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourceReadRows = unsafe extern "C" fn(
    *mut CugeoGeometryCudfParquetSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfParquetRowRange,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfParquetRangeReadInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ParquetSourcePlanScan = unsafe extern "C" fn(
    *mut CugeoGeometryCudfParquetSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfParquetScanRequest,
    *mut CugeoGeometryCudfParquetRowRange,
    u64,
    *mut CugeoGeometryCudfParquetScanPlanInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableCopySourceRowsHost = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    *mut u64,
    u64,
    *mut u64,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfTableInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    u64,
    *mut CugeoGeometryCudfTableColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableBorrowColumnCuda = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    u64,
    *mut CugeoGeometryCudfTableCudaColumnView,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableReleaseColumnStorage = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    u64,
    *mut u64,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableRetain = unsafe extern "C" fn(*mut CugeoGeometryCudfTable);
type TableRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfTable);
type Execute = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfProgram,
    *const CugeoGeometryCudfExecuteDesc,
    *mut *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ExecuteStreamed = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfProgram,
    *const CugeoGeometryCudfExecuteDesc,
    *const CugeoGeometryCudfTableChunkStream,
    *const CugeoGeometryCudfTablePartitionStream,
    u64,
    *mut *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ExecuteResultStream = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *mut CugeoGeometryCudfProgram,
    *const CugeoGeometryCudfExecuteDesc,
    u64,
    *mut *mut CugeoGeometryCudfResultStream,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultStreamNext = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResultStream,
    *mut *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultStreamRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfResultStream);
type ResultStreamExportArrowSchema = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResultStream,
    *const crate::data::c_abi::CugeoGeometryCudfArrowExportOptions,
    *mut crate::data::arrow::ArrowSchema,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfResultInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultGetHostLayout = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfHostTableLayout,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultToHost = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *mut CugeoGeometryCudfMutableHostTableDesc,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultExportArrowDevice = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *const crate::data::c_abi::CugeoGeometryCudfCudaConsumer,
    *const crate::data::c_abi::CugeoGeometryCudfArrowExportOptions,
    *mut crate::data::arrow::ArrowSchema,
    *mut crate::data::arrow::ArrowDeviceArray,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultExportArrowSchema = unsafe extern "C" fn(
    *mut CugeoGeometryCudfResult,
    *const crate::data::c_abi::CugeoGeometryCudfArrowExportOptions,
    *mut crate::data::arrow::ArrowSchema,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ResultRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfResult);
type ContextDecodeWkbDevice = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudaCudaWkbColumnDesc,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type SpatialGeometryRelease = unsafe extern "C" fn(*mut c_void);
type ShapefileSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfShapefileSourceDesc,
    *mut *mut CugeoGeometryCudfShapefileSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ShapefileSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfShapefileSource);
type ShapefileSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfShapefileSource,
    *mut CugeoGeometryCudfShapefileSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ShapefileSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfShapefileSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ShapefileSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfShapefileSource,
    *const CugeoGeometryCudfParquetProjection,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ShapefileSourceDecodeGeometry = unsafe extern "C" fn(
    *mut CugeoGeometryCudfShapefileSource,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type FilegdbSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfFilegdbSourceDesc,
    *mut *mut CugeoGeometryCudfFilegdbSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type FilegdbSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfFilegdbSource);
type FilegdbSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfFilegdbSource,
    *mut CugeoGeometryCudfFilegdbSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type FilegdbSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfFilegdbSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type FilegdbSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfFilegdbSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfFilegdbSelection,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudfTable,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;

type KmlSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfKmlSourceDesc,
    *mut *mut CugeoGeometryCudfKmlSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type KmlSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfKmlSource);
type KmlSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfKmlSource,
    *mut CugeoGeometryCudfKmlSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type KmlSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfKmlSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type KmlSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfKmlSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfParquetRowRange,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudfTable,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;

type GeoPackageSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfGeopackageSourceDesc,
    *mut *mut CugeoGeometryCudfGeopackageSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoPackageSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfGeopackageSource);
type GeoPackageSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfGeopackageSource,
    *mut CugeoGeometryCudfGeopackageSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoPackageSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfGeopackageSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoPackageSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfGeopackageSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfParquetRowRange,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudfTable,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;

type OsmPbfSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfOsmPbfSourceDesc,
    *mut *mut CugeoGeometryCudfOsmPbfSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type OsmPbfSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfOsmPbfSource);
type OsmPbfSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfOsmPbfSource,
    *mut CugeoGeometryCudfOsmPbfSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type OsmPbfSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfOsmPbfSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type OsmPbfSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfOsmPbfSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfParquetRowRange,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudfTable,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;

type FlatGeobufSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfFlatGeobufSourceDesc,
    *mut *mut CugeoGeometryCudfFlatGeobufSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type FlatGeobufSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfFlatGeobufSource);
type FlatGeobufSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfFlatGeobufSource,
    *mut CugeoGeometryCudfFlatGeobufSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type FlatGeobufSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfFlatGeobufSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type FlatGeobufSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfFlatGeobufSource,
    *const CugeoGeometryCudfParquetProjection,
    *const CugeoGeometryCudfFlatGeobufSelection,
    u32,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudfTable,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type CsvSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfCsvSourceDesc,
    *mut *mut CugeoGeometryCudfCsvSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type CsvSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfCsvSource);
type CsvSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfCsvSource,
    *mut CugeoGeometryCudfCsvSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type CsvSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfCsvSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type CsvSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfCsvSource,
    *const CugeoGeometryCudfParquetProjection,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type CsvSourceDecodeGeometry = unsafe extern "C" fn(
    *mut CugeoGeometryCudfCsvSource,
    u32,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfCsvGeometryReport,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoJsonSourceOpen = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const CugeoGeometryCudfGeojsonSourceDesc,
    *mut *mut CugeoGeometryCudfGeojsonSource,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoJsonSourceRelease = unsafe extern "C" fn(*mut CugeoGeometryCudfGeojsonSource);
type GeoJsonSourceGetInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfGeojsonSource,
    *mut CugeoGeometryCudfGeojsonSourceInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoJsonSourceGetColumnInfo = unsafe extern "C" fn(
    *mut CugeoGeometryCudfGeojsonSource,
    u64,
    *mut CugeoGeometryCudfParquetColumnInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoJsonSourceRead = unsafe extern "C" fn(
    *mut CugeoGeometryCudfGeojsonSource,
    *const CugeoGeometryCudfParquetProjection,
    *mut *mut CugeoGeometryCudfTable,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoJsonSourceDecodeGeometry = unsafe extern "C" fn(
    *mut CugeoGeometryCudfGeojsonSource,
    u32,
    *const CugeoGeometryCudaGeometryIdentity,
    u32,
    *mut CugeoGeometryCudfDecodeRejections,
    *mut *mut CugeoGeometryCudaGeometry,
    *mut CugeoGeometryCudaGeometryInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type TableScanWkbDimensions = unsafe extern "C" fn(
    *mut CugeoGeometryCudfTable,
    u64,
    *mut u32,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type GeoParquetWrite = unsafe extern "C" fn(
    *mut CugeoGeometryCudfContext,
    *const crate::data::c_abi::CugeoGeometryCudfGeoParquetWriteDesc,
    *mut crate::data::c_abi::CugeoGeometryCudfGeoParquetWriteInfo,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;

pub(super) struct NativeSymbols {
    pub(super) get_build_identity: GetBuildIdentity,
    pub(super) device_reserve_policy_set: DeviceReservePolicySet,
    pub(super) device_reserve_release: DeviceReserveRelease,
    pub(super) io_pinned_cache_trim: IoPinnedCacheTrim,
    pub(super) device_reserve_get: DeviceReserveGet,
    pub(super) device_free_get: DeviceFreeGet,
    pub(super) pinned_host_staging_get: PinnedHostStagingGet,
    pub(super) pinned_host_pool_size_set: PinnedHostPoolSizeSet,
    pub(super) context_create: ContextCreate,
    pub(super) context_get_info: ContextGetInfo,
    pub(super) context_order_cudf_producer: ContextOrderCudfProducer,
    pub(super) context_bind_input_stream: ContextBindInputStream,
    pub(super) context_get_device_memory: ContextGetDeviceMemory,
    pub(super) device_reserve_grow: DeviceReserveGrow,
    pub(super) context_decode_wkb_device: ContextDecodeWkbDevice,
    pub(super) context_release: ContextRelease,
    pub(super) program_compile: ProgramCompile,
    pub(super) program_get_info: ProgramGetInfo,
    pub(super) program_release: ProgramRelease,
    pub(super) program_retain: ProgramRetain,
    pub(super) table_create_alias_owner: TableCreateAliasOwner,
    pub(super) external_owner_release: ExternalOwnerRelease,
    pub(super) external_owner_create: ExternalOwnerCreate,
    pub(super) table_import_arrow: TableImportArrow,
    pub(super) table_geometry_source: crate::data::c_abi::CugeoGeometryCudfTableGeometrySource,
    pub(super) table_export_geometry_arrow:
        crate::data::c_abi::CugeoGeometryCudfTableExportGeometryArrow,
    pub(super) table_validate_geometry_occurrences:
        crate::data::c_abi::CugeoGeometryCudfTableValidateGeometryOccurrences,
    pub(super) table_gather_geometry: crate::data::c_abi::CugeoGeometryCudfTableGatherGeometry,
    pub(super) table_factorize_geometry:
        crate::data::c_abi::CugeoGeometryCudfTableFactorizeGeometry,
    pub(super) table_import_arrow_begin: TableImportArrowBegin,
    pub(super) table_import_arrow_append: TableImportArrowAppend,
    pub(super) table_import_arrow_finish: TableImportArrowFinish,
    pub(super) arrow_import_release: ArrowImportRelease,
    pub(super) table_select_source_columns: TableSelectSourceColumns,
    pub(super) table_select_source_columns_zero_rows: TableSelectSourceColumnsZeroRows,
    pub(super) table_get_source_column_info: TableGetSourceColumnInfo,
    pub(super) table_get_source_geometry: TableGetSourceGeometry,
    pub(super) table_import: TableImport,
    pub(super) provider_spatial_table_import: ProviderSpatialTableImport,
    pub(super) parquet_source_open: ParquetSourceOpen,
    pub(super) parquet_source_retain: ParquetSourceRetain,
    pub(super) parquet_source_release: ParquetSourceRelease,
    pub(super) prepared_geometry_create: PreparedGeometryCreate,
    pub(super) prepared_geometry_release: PreparedGeometryRelease,
    pub(super) prepared_geometry_get_info: PreparedGeometryGetInfo,
    pub(super) prepared_geometry_check_source: PreparedGeometryCheckSource,
    pub(super) prepared_geometry_evict_index: PreparedGeometryEvictIndex,
    pub(super) parquet_source_get_info: ParquetSourceGetInfo,
    pub(super) parquet_source_get_file_stamp: ParquetSourceGetFileStamp,
    pub(super) parquet_source_get_column_info: ParquetSourceGetColumnInfo,
    pub(super) parquet_source_read: ParquetSourceRead,
    pub(super) parquet_source_read_filtered: ParquetSourceReadFiltered,
    pub(super) parquet_source_read_rows: ParquetSourceReadRows,
    pub(super) parquet_source_plan_scan: ParquetSourcePlanScan,
    pub(super) table_copy_source_rows_host: TableCopySourceRowsHost,
    pub(super) table_get_info: TableGetInfo,
    pub(super) table_get_column_info: TableGetColumnInfo,
    pub(super) table_borrow_column_cuda: TableBorrowColumnCuda,
    pub(super) table_release_column_storage: TableReleaseColumnStorage,
    pub(super) table_retain: TableRetain,
    pub(super) table_release: TableRelease,
    pub(super) execute: Execute,
    pub(super) execute_streamed: ExecuteStreamed,
    pub(super) execute_result_stream: ExecuteResultStream,
    pub(super) result_stream_next: ResultStreamNext,
    pub(super) result_stream_release: ResultStreamRelease,
    pub(super) result_stream_export_arrow_schema: ResultStreamExportArrowSchema,
    pub(super) result_get_info: ResultGetInfo,
    pub(super) result_get_host_layout: ResultGetHostLayout,
    pub(super) result_to_host: ResultToHost,
    pub(super) result_export_arrow_device: ResultExportArrowDevice,
    pub(super) result_export_arrow_schema: ResultExportArrowSchema,
    pub(super) result_release: ResultRelease,
    pub(super) spatial_geometry_release: SpatialGeometryRelease,
    pub(super) shapefile_source_open: ShapefileSourceOpen,
    pub(super) shapefile_source_release: ShapefileSourceRelease,
    pub(super) shapefile_source_get_info: ShapefileSourceGetInfo,
    pub(super) shapefile_source_get_column_info: ShapefileSourceGetColumnInfo,
    pub(super) shapefile_source_read: ShapefileSourceRead,
    pub(super) shapefile_source_decode_geometry: ShapefileSourceDecodeGeometry,
    pub(super) geoparquet_write: GeoParquetWrite,
    pub(super) table_scan_wkb_dimensions: TableScanWkbDimensions,
    pub(super) filegdb_source_open: FilegdbSourceOpen,
    pub(super) filegdb_source_release: FilegdbSourceRelease,
    pub(super) filegdb_source_get_info: FilegdbSourceGetInfo,
    pub(super) filegdb_source_get_column_info: FilegdbSourceGetColumnInfo,
    pub(super) filegdb_source_read: FilegdbSourceRead,
    pub(super) kml_source_open: KmlSourceOpen,
    pub(super) kml_source_release: KmlSourceRelease,
    pub(super) kml_source_get_info: KmlSourceGetInfo,
    pub(super) kml_source_get_column_info: KmlSourceGetColumnInfo,
    pub(super) kml_source_read: KmlSourceRead,
    pub(super) geopackage_source_open: GeoPackageSourceOpen,
    pub(super) geopackage_source_release: GeoPackageSourceRelease,
    pub(super) geopackage_source_get_info: GeoPackageSourceGetInfo,
    pub(super) geopackage_source_get_column_info: GeoPackageSourceGetColumnInfo,
    pub(super) geopackage_source_read: GeoPackageSourceRead,
    pub(super) osm_pbf_source_open: OsmPbfSourceOpen,
    pub(super) osm_pbf_source_release: OsmPbfSourceRelease,
    pub(super) osm_pbf_source_get_info: OsmPbfSourceGetInfo,
    pub(super) osm_pbf_source_get_column_info: OsmPbfSourceGetColumnInfo,
    pub(super) osm_pbf_source_read: OsmPbfSourceRead,
    pub(super) flatgeobuf_source_open: FlatGeobufSourceOpen,
    pub(super) flatgeobuf_source_release: FlatGeobufSourceRelease,
    pub(super) flatgeobuf_source_get_info: FlatGeobufSourceGetInfo,
    pub(super) flatgeobuf_source_get_column_info: FlatGeobufSourceGetColumnInfo,
    pub(super) flatgeobuf_source_read: FlatGeobufSourceRead,
    pub(super) csv_source_open: CsvSourceOpen,
    pub(super) csv_source_release: CsvSourceRelease,
    pub(super) csv_source_get_info: CsvSourceGetInfo,
    pub(super) csv_source_get_column_info: CsvSourceGetColumnInfo,
    pub(super) csv_source_read: CsvSourceRead,
    pub(super) csv_source_decode_geometry: CsvSourceDecodeGeometry,
    pub(super) geojson_source_read: GeoJsonSourceRead,
    pub(super) geojson_source_decode_geometry: GeoJsonSourceDecodeGeometry,
    pub(super) geojson_source_open: GeoJsonSourceOpen,
    pub(super) geojson_source_release: GeoJsonSourceRelease,
    pub(super) geojson_source_get_info: GeoJsonSourceGetInfo,
    pub(super) geojson_source_get_column_info: GeoJsonSourceGetColumnInfo,
}

impl NativeSymbols {
    pub(super) unsafe fn load(library: &Library) -> Result<Self, NativeGroupedRequestError> {
        macro_rules! symbol {
            ($ty:ty, $name:literal) => {{
                // SAFETY: bootstrap selected the exact cugeo-geometry-cudf image. Each
                // requested name and signature follows the public C ABI, and
                // the owning `Library` outlives the copied function pointer.
                let resolved = unsafe { library.get::<$ty>(concat!($name, "\0").as_bytes()) }
                    .map_err(|error| NativeGroupedRequestError::load($name, error))?;
                *resolved
            }};
        }
        let contract = symbol!(
            crate::data::c_abi::CugeoGeometryCudfSpatialContractDigest,
            "cugeo_geometry_cudf_spatial_contract_digest"
        );
        // SAFETY: the descriptor-free scalar has image lifetime. No SDK record
        // is resolved or interpreted until it matches the packaged expectation.
        let actual = unsafe { contract() };
        if actual.is_null()
            || unsafe { std::ffi::CStr::from_ptr(actual) }.to_bytes_with_nul()
                != cugeo_geometry_cuda::raw::CONTRACT_DIGEST
        {
            return Err(NativeGroupedRequestError::load(
                "cugeo_geometry_cudf_spatial_contract_digest",
                "cugeo-geometry-cuda public contract mismatch",
            ));
        }
        Ok(Self {
            get_build_identity: symbol!(GetBuildIdentity, "cugeo_geometry_cudf_get_build_identity"),
            device_reserve_policy_set: symbol!(
                DeviceReservePolicySet,
                "cugeo_geometry_cudf_device_reserve_policy_set"
            ),
            device_reserve_release: symbol!(
                DeviceReserveRelease,
                "cugeo_geometry_cudf_device_reserve_release"
            ),
            io_pinned_cache_trim: symbol!(
                IoPinnedCacheTrim,
                "cugeo_geometry_cudf_io_pinned_cache_trim"
            ),
            device_reserve_get: symbol!(DeviceReserveGet, "cugeo_geometry_cudf_device_reserve_get"),
            device_free_get: symbol!(DeviceFreeGet, "cugeo_geometry_cudf_device_free_get"),
            pinned_host_staging_get: symbol!(
                PinnedHostStagingGet,
                "cugeo_geometry_cudf_pinned_host_staging_get"
            ),
            pinned_host_pool_size_set: symbol!(
                PinnedHostPoolSizeSet,
                "cugeo_geometry_cudf_pinned_host_pool_size_set"
            ),
            context_create: symbol!(ContextCreate, "cugeo_geometry_cudf_context_create"),
            context_get_info: symbol!(ContextGetInfo, "cugeo_geometry_cudf_context_get_info"),
            context_order_cudf_producer: symbol!(
                ContextOrderCudfProducer,
                "cugeo_geometry_cudf_context_order_cudf_producer"
            ),
            context_bind_input_stream: symbol!(
                ContextBindInputStream,
                "cugeo_geometry_cudf_context_bind_input_stream"
            ),
            context_get_device_memory: symbol!(
                ContextGetDeviceMemory,
                "cugeo_geometry_cudf_context_get_device_memory"
            ),
            device_reserve_grow: symbol!(
                DeviceReserveGrow,
                "cugeo_geometry_cudf_device_reserve_grow"
            ),
            context_decode_wkb_device: symbol!(
                ContextDecodeWkbDevice,
                "cugeo_geometry_cudf_context_decode_wkb_device"
            ),
            context_release: symbol!(ContextRelease, "cugeo_geometry_cudf_context_release"),
            program_compile: symbol!(
                ProgramCompile,
                "cugeo_geometry_cudf_program_compile_records"
            ),
            program_get_info: symbol!(ProgramGetInfo, "cugeo_geometry_cudf_program_get_info"),
            program_release: symbol!(ProgramRelease, "cugeo_geometry_cudf_program_release"),
            program_retain: symbol!(ProgramRetain, "cugeo_geometry_cudf_program_retain"),
            table_create_alias_owner: symbol!(
                TableCreateAliasOwner,
                "cugeo_geometry_cudf_table_create_alias_owner"
            ),
            external_owner_release: symbol!(
                ExternalOwnerRelease,
                "cugeo_geometry_cudf_external_owner_release"
            ),
            external_owner_create: symbol!(
                ExternalOwnerCreate,
                "cugeo_geometry_cudf_external_owner_create"
            ),
            table_import_arrow: symbol!(TableImportArrow, "cugeo_geometry_cudf_table_import_arrow"),
            table_geometry_source: symbol!(
                crate::data::c_abi::CugeoGeometryCudfTableGeometrySource,
                "cugeo_geometry_cudf_table_geometry_source"
            ),
            table_export_geometry_arrow: symbol!(
                crate::data::c_abi::CugeoGeometryCudfTableExportGeometryArrow,
                "cugeo_geometry_cudf_table_export_geometry_arrow"
            ),
            table_validate_geometry_occurrences: symbol!(
                crate::data::c_abi::CugeoGeometryCudfTableValidateGeometryOccurrences,
                "cugeo_geometry_cudf_table_validate_geometry_occurrences"
            ),
            table_gather_geometry: symbol!(
                crate::data::c_abi::CugeoGeometryCudfTableGatherGeometry,
                "cugeo_geometry_cudf_table_gather_geometry"
            ),
            table_factorize_geometry: symbol!(
                crate::data::c_abi::CugeoGeometryCudfTableFactorizeGeometry,
                "cugeo_geometry_cudf_table_factorize_geometry"
            ),
            table_import_arrow_begin: symbol!(
                TableImportArrowBegin,
                "cugeo_geometry_cudf_table_import_arrow_begin"
            ),
            table_import_arrow_append: symbol!(
                TableImportArrowAppend,
                "cugeo_geometry_cudf_table_import_arrow_append"
            ),
            table_import_arrow_finish: symbol!(
                TableImportArrowFinish,
                "cugeo_geometry_cudf_table_import_arrow_finish"
            ),
            arrow_import_release: symbol!(
                ArrowImportRelease,
                "cugeo_geometry_cudf_arrow_import_release"
            ),
            table_select_source_columns: symbol!(
                TableSelectSourceColumns,
                "cugeo_geometry_cudf_table_select_source_columns"
            ),
            table_select_source_columns_zero_rows: symbol!(
                TableSelectSourceColumnsZeroRows,
                "cugeo_geometry_cudf_table_select_source_columns_zero_rows"
            ),
            table_get_source_column_info: symbol!(
                TableGetSourceColumnInfo,
                "cugeo_geometry_cudf_table_get_source_column_info"
            ),
            table_get_source_geometry: symbol!(
                TableGetSourceGeometry,
                "cugeo_geometry_cudf_table_get_source_geometry"
            ),
            table_import: symbol!(TableImport, "cugeo_geometry_cudf_table_import"),
            provider_spatial_table_import: symbol!(
                ProviderSpatialTableImport,
                "cugeo_geometry_cudf_table_import_provider_spatial"
            ),
            parquet_source_open: symbol!(
                ParquetSourceOpen,
                "cugeo_geometry_cudf_parquet_source_open"
            ),
            parquet_source_retain: symbol!(
                ParquetSourceRetain,
                "cugeo_geometry_cudf_parquet_source_retain"
            ),
            parquet_source_release: symbol!(
                ParquetSourceRelease,
                "cugeo_geometry_cudf_parquet_source_release"
            ),
            prepared_geometry_create: symbol!(
                PreparedGeometryCreate,
                "cugeo_geometry_cudf_prepared_geometry_create"
            ),
            prepared_geometry_release: symbol!(
                PreparedGeometryRelease,
                "cugeo_geometry_cudf_prepared_geometry_release"
            ),
            prepared_geometry_get_info: symbol!(
                PreparedGeometryGetInfo,
                "cugeo_geometry_cudf_prepared_geometry_get_info"
            ),
            prepared_geometry_check_source: symbol!(
                PreparedGeometryCheckSource,
                "cugeo_geometry_cudf_prepared_geometry_check_source"
            ),
            prepared_geometry_evict_index: symbol!(
                PreparedGeometryEvictIndex,
                "cugeo_geometry_cudf_prepared_geometry_evict_index"
            ),
            parquet_source_get_info: symbol!(
                ParquetSourceGetInfo,
                "cugeo_geometry_cudf_parquet_source_get_info"
            ),
            parquet_source_get_file_stamp: symbol!(
                ParquetSourceGetFileStamp,
                "cugeo_geometry_cudf_parquet_source_get_file_stamp"
            ),
            parquet_source_get_column_info: symbol!(
                ParquetSourceGetColumnInfo,
                "cugeo_geometry_cudf_parquet_source_get_column_info"
            ),
            parquet_source_read: symbol!(
                ParquetSourceRead,
                "cugeo_geometry_cudf_parquet_source_read"
            ),
            parquet_source_read_filtered: symbol!(
                ParquetSourceReadFiltered,
                "cugeo_geometry_cudf_parquet_source_read_filtered"
            ),
            parquet_source_read_rows: symbol!(
                ParquetSourceReadRows,
                "cugeo_geometry_cudf_parquet_source_read_rows"
            ),
            parquet_source_plan_scan: symbol!(
                ParquetSourcePlanScan,
                "cugeo_geometry_cudf_parquet_source_plan_scan"
            ),
            table_copy_source_rows_host: symbol!(
                TableCopySourceRowsHost,
                "cugeo_geometry_cudf_table_copy_source_rows_host"
            ),
            table_get_info: symbol!(TableGetInfo, "cugeo_geometry_cudf_table_get_info"),
            table_get_column_info: symbol!(
                TableGetColumnInfo,
                "cugeo_geometry_cudf_table_get_column_info"
            ),
            table_borrow_column_cuda: symbol!(
                TableBorrowColumnCuda,
                "cugeo_geometry_cudf_table_borrow_column_cuda"
            ),
            table_release_column_storage: symbol!(
                TableReleaseColumnStorage,
                "cugeo_geometry_cudf_table_release_column_storage"
            ),
            table_retain: symbol!(TableRetain, "cugeo_geometry_cudf_table_retain"),
            table_release: symbol!(TableRelease, "cugeo_geometry_cudf_table_release"),
            execute: symbol!(Execute, "cugeo_geometry_cudf_execute"),
            execute_streamed: symbol!(ExecuteStreamed, "cugeo_geometry_cudf_execute_streamed"),
            execute_result_stream: symbol!(
                ExecuteResultStream,
                "cugeo_geometry_cudf_execute_result_stream"
            ),
            result_stream_next: symbol!(ResultStreamNext, "cugeo_geometry_cudf_result_stream_next"),
            result_stream_release: symbol!(
                ResultStreamRelease,
                "cugeo_geometry_cudf_result_stream_release"
            ),
            result_stream_export_arrow_schema: symbol!(
                ResultStreamExportArrowSchema,
                "cugeo_geometry_cudf_result_stream_export_arrow_schema"
            ),
            result_get_info: symbol!(ResultGetInfo, "cugeo_geometry_cudf_result_get_info"),
            result_get_host_layout: symbol!(
                ResultGetHostLayout,
                "cugeo_geometry_cudf_result_get_host_layout"
            ),
            result_to_host: symbol!(ResultToHost, "cugeo_geometry_cudf_result_to_host"),
            result_export_arrow_device: symbol!(
                ResultExportArrowDevice,
                "cugeo_geometry_cudf_result_export_arrow_device"
            ),
            result_export_arrow_schema: symbol!(
                ResultExportArrowSchema,
                "cugeo_geometry_cudf_result_export_arrow_schema"
            ),
            result_release: symbol!(ResultRelease, "cugeo_geometry_cudf_result_release"),
            spatial_geometry_release: symbol!(
                SpatialGeometryRelease,
                "cugeo_geometry_cudf_spatial_geometry_release"
            ),
            shapefile_source_open: symbol!(
                ShapefileSourceOpen,
                "cugeo_geometry_cudf_shapefile_source_open"
            ),
            shapefile_source_release: symbol!(
                ShapefileSourceRelease,
                "cugeo_geometry_cudf_shapefile_source_release"
            ),
            shapefile_source_get_info: symbol!(
                ShapefileSourceGetInfo,
                "cugeo_geometry_cudf_shapefile_source_get_info"
            ),
            shapefile_source_get_column_info: symbol!(
                ShapefileSourceGetColumnInfo,
                "cugeo_geometry_cudf_shapefile_source_get_column_info"
            ),
            shapefile_source_read: symbol!(
                ShapefileSourceRead,
                "cugeo_geometry_cudf_shapefile_source_read"
            ),
            shapefile_source_decode_geometry: symbol!(
                ShapefileSourceDecodeGeometry,
                "cugeo_geometry_cudf_shapefile_source_decode_geometry"
            ),
            geoparquet_write: symbol!(GeoParquetWrite, "cugeo_geometry_cudf_geoparquet_write"),
            table_scan_wkb_dimensions: symbol!(
                TableScanWkbDimensions,
                "cugeo_geometry_cudf_table_scan_wkb_dimensions"
            ),
            filegdb_source_open: symbol!(
                FilegdbSourceOpen,
                "cugeo_geometry_cudf_filegdb_source_open"
            ),
            filegdb_source_release: symbol!(
                FilegdbSourceRelease,
                "cugeo_geometry_cudf_filegdb_source_release"
            ),
            filegdb_source_get_info: symbol!(
                FilegdbSourceGetInfo,
                "cugeo_geometry_cudf_filegdb_source_get_info"
            ),
            filegdb_source_get_column_info: symbol!(
                FilegdbSourceGetColumnInfo,
                "cugeo_geometry_cudf_filegdb_source_get_column_info"
            ),
            filegdb_source_read: symbol!(
                FilegdbSourceRead,
                "cugeo_geometry_cudf_filegdb_source_read"
            ),
            kml_source_open: symbol!(KmlSourceOpen, "cugeo_geometry_cudf_kml_source_open"),
            kml_source_release: symbol!(KmlSourceRelease, "cugeo_geometry_cudf_kml_source_release"),
            kml_source_get_info: symbol!(
                KmlSourceGetInfo,
                "cugeo_geometry_cudf_kml_source_get_info"
            ),
            kml_source_get_column_info: symbol!(
                KmlSourceGetColumnInfo,
                "cugeo_geometry_cudf_kml_source_get_column_info"
            ),
            kml_source_read: symbol!(KmlSourceRead, "cugeo_geometry_cudf_kml_source_read"),
            geopackage_source_open: symbol!(
                GeoPackageSourceOpen,
                "cugeo_geometry_cudf_geopackage_source_open"
            ),
            geopackage_source_release: symbol!(
                GeoPackageSourceRelease,
                "cugeo_geometry_cudf_geopackage_source_release"
            ),
            geopackage_source_get_info: symbol!(
                GeoPackageSourceGetInfo,
                "cugeo_geometry_cudf_geopackage_source_get_info"
            ),
            geopackage_source_get_column_info: symbol!(
                GeoPackageSourceGetColumnInfo,
                "cugeo_geometry_cudf_geopackage_source_get_column_info"
            ),
            geopackage_source_read: symbol!(
                GeoPackageSourceRead,
                "cugeo_geometry_cudf_geopackage_source_read"
            ),
            osm_pbf_source_open: symbol!(
                OsmPbfSourceOpen,
                "cugeo_geometry_cudf_osm_pbf_source_open"
            ),
            osm_pbf_source_release: symbol!(
                OsmPbfSourceRelease,
                "cugeo_geometry_cudf_osm_pbf_source_release"
            ),
            osm_pbf_source_get_info: symbol!(
                OsmPbfSourceGetInfo,
                "cugeo_geometry_cudf_osm_pbf_source_get_info"
            ),
            osm_pbf_source_get_column_info: symbol!(
                OsmPbfSourceGetColumnInfo,
                "cugeo_geometry_cudf_osm_pbf_source_get_column_info"
            ),
            osm_pbf_source_read: symbol!(
                OsmPbfSourceRead,
                "cugeo_geometry_cudf_osm_pbf_source_read"
            ),
            flatgeobuf_source_open: symbol!(
                FlatGeobufSourceOpen,
                "cugeo_geometry_cudf_flatgeobuf_source_open"
            ),
            flatgeobuf_source_release: symbol!(
                FlatGeobufSourceRelease,
                "cugeo_geometry_cudf_flatgeobuf_source_release"
            ),
            flatgeobuf_source_get_info: symbol!(
                FlatGeobufSourceGetInfo,
                "cugeo_geometry_cudf_flatgeobuf_source_get_info"
            ),
            flatgeobuf_source_get_column_info: symbol!(
                FlatGeobufSourceGetColumnInfo,
                "cugeo_geometry_cudf_flatgeobuf_source_get_column_info"
            ),
            flatgeobuf_source_read: symbol!(
                FlatGeobufSourceRead,
                "cugeo_geometry_cudf_flatgeobuf_source_read"
            ),
            csv_source_open: symbol!(CsvSourceOpen, "cugeo_geometry_cudf_csv_source_open"),
            csv_source_release: symbol!(CsvSourceRelease, "cugeo_geometry_cudf_csv_source_release"),
            csv_source_get_info: symbol!(
                CsvSourceGetInfo,
                "cugeo_geometry_cudf_csv_source_get_info"
            ),
            csv_source_get_column_info: symbol!(
                CsvSourceGetColumnInfo,
                "cugeo_geometry_cudf_csv_source_get_column_info"
            ),
            csv_source_read: symbol!(CsvSourceRead, "cugeo_geometry_cudf_csv_source_read"),
            csv_source_decode_geometry: symbol!(
                CsvSourceDecodeGeometry,
                "cugeo_geometry_cudf_csv_source_decode_geometry"
            ),
            geojson_source_read: symbol!(
                GeoJsonSourceRead,
                "cugeo_geometry_cudf_geojson_source_read"
            ),
            geojson_source_decode_geometry: symbol!(
                GeoJsonSourceDecodeGeometry,
                "cugeo_geometry_cudf_geojson_source_decode_geometry"
            ),
            geojson_source_open: symbol!(
                GeoJsonSourceOpen,
                "cugeo_geometry_cudf_geojson_source_open"
            ),
            geojson_source_release: symbol!(
                GeoJsonSourceRelease,
                "cugeo_geometry_cudf_geojson_source_release"
            ),
            geojson_source_get_info: symbol!(
                GeoJsonSourceGetInfo,
                "cugeo_geometry_cudf_geojson_source_get_info"
            ),
            geojson_source_get_column_info: symbol!(
                GeoJsonSourceGetColumnInfo,
                "cugeo_geometry_cudf_geojson_source_get_column_info"
            ),
        })
    }
}
