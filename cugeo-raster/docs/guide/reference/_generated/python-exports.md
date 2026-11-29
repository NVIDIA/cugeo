<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
<!-- Generated from cugeo-raster/cugeo/raster Python sources and tests/api/inspect_public_api.py. -->

## Generated export index

The index follows the literal public exports in the Python source. Function signatures
preserve parameter names, defaults, and annotations. The binding column identifies
re-exports and imported definitions. Runtime route conditions belong with each operation.

### `cugeo.raster`

| Export | Declaration | Binding |
| --- | --- | --- |
| `__version__` | Attribute | — |
| `Affine` | Imported binding | `affine.Affine` |
| `Band` | Class | `cugeo.raster.io._band.Band` |
| `BoundingBox` | Class | `cugeo.raster.io._values.BoundingBox` |
| `CRS` | Class | `cugeo.proj.crs.CRS` |
| `ColorInterp` | Class | `cugeo.raster.io._values.ColorInterp` |
| `CugeoRasterError` | Class | `cugeo.raster._ffi.errors.CugeoRasterError` |
| `DType` | Class | `cugeo.raster.io._types.DType` |
| `DatasetReadPending` | Class | `cugeo.raster.io._jpeg2000_queue.DatasetReadPending` |
| `DatasetReader` | Class | `cugeo.raster.io._reader.DatasetReader` |
| `DatasetWriteBudget` | Class | `cugeo.raster.io._types.DatasetWriteBudget` |
| `DatasetWriteReceipt` | Class | `cugeo.raster.io._types.DatasetWriteReceipt` |
| `DatasetWriter` | Class | `cugeo.raster.io._writer.DatasetWriter` |
| `Layout` | Class | `cugeo.raster.io._types.Layout` |
| `MaskFlags` | Class | `cugeo.raster.io._types.MaskFlags` |
| `OrthorectificationPlan` | Class | `cugeo.raster._operations.ortho_host.Orthorectify` |
| `OrthorectificationReceipt` | Class | `cugeo.raster._facade.OrthorectificationReceipt` |
| `OrthorectificationResult` | Class | `cugeo.raster._facade.OrthorectificationResult` |
| `OverviewPolicy` | Class | `cugeo.raster.io._types.OverviewPolicy` |
| `Profile` | Class | `cugeo.raster.io._values.Profile` |
| `RasterWriteProfile` | Class | `cugeo.raster.io._types.RasterWriteProfile` |
| `Reducer` | Class | `cugeo.raster._operations.composite.Reducer` |
| `RpcGridProposal` | Class | `cugeo.raster._rpc_grid.RpcGridProposal` |
| `Sentinel2Band` | Class | `cugeo.raster.io.sentinel2.Sentinel2Band` |
| `Sentinel2Conversion` | Class | `cugeo.raster.io.sentinel2.Sentinel2Conversion` |
| `Sentinel2Product` | Class | `cugeo.raster.io.sentinel2.Sentinel2Product` |
| `Sentinel2Radiometry` | Class | `cugeo.raster.io.sentinel2.Sentinel2Radiometry` |
| `Sentinel2SourceOffset` | Class | `cugeo.raster.io.sentinel2.Sentinel2SourceOffset` |
| `Sentinel2SourceOffsetState` | Class | `cugeo.raster.io.sentinel2.Sentinel2SourceOffsetState` |
| `TemporalComposite` | Class | `cugeo.raster._operations.composite.Composite` |
| `UnsupportedError` | Class | `cugeo.raster._ffi.errors.UnsupportedError` |
| `band` | `band(ds, bidx)` | `cugeo.raster.io._band.band` |
| `cuda` | Module | — |
| `diagnostics` | Module | — |
| `errors` | Module | — |
| `geolocation` | Module | — |
| `io` | Module | — |
| `lowlevel` | Module | — |
| `open` | `open(path: os.PathLike[str] \| str, mode: str='r', *, cache_bytes: int=0, profile: RasterWriteProfile \| Mapping \| None=None, **creation) -> Any` | `cugeo.raster.io._reader.open` |
| `orthorectify` | `orthorectify(image: os.PathLike[str] \| str \| DatasetReader, dem: os.PathLike[str] \| str \| DatasetReader, *, out: Any, destination_transform: Affine, destination_crs: Any, terrain_vertical_reference: Any, terrain_grid_directory: os.PathLike[str] \| str \| None=None, terrain_coordinate_epoch: float \| None=None, resampling: Resampling=Resampling.bilinear, terrain_resampling: Resampling=Resampling.bilinear, terrain_units: str='metre', output_fill: float=0, preferred_shape: tuple[int, int]=(1024, 1024), minimum_shape: tuple[int, int]=(64, 64), memory_budget_bytes: int \| None=None, stream: int \| Any \| None=None, context: int \| None=None, return_status: bool=False, return_receipt: bool=False) -> Any` | `cugeo.raster._facade.orthorectify` |
| `plan_rpc_grid` | `plan_rpc_grid(image: os.PathLike[str] \| str \| DatasetReader \| _core.RpcModel, *, source_shape: tuple[int, int] \| None=None, destination_crs: Any \| None=None, resolution: float \| tuple[float, float] \| None=None, height: float=0.0, height_range: tuple[float, float] \| None=None, boundary_samples_per_edge: int=9) -> RpcGridProposal` | `cugeo.raster._rpc_grid.plan_rpc_grid` |
| `rpc` | Module | — |
| `transform` | Module | — |
| `warp` | Module | — |
| `warp_affine` | `warp_affine(source: Any, destination_to_source: Affine, *, destination_shape: Sequence[int] \| None=None, out: Any \| None=None, resampling: Resampling=Resampling.nearest, source_nodata: float \| None=None, output_fill: float=0, source_validity: Any \| None=None, stream: int \| Any \| None=None, return_status: bool=False, return_receipt: bool=False) -> Any` | `cugeo.raster._facade.warp_affine` |
| `windows` | Module | — |

### `cugeo.raster._composite_cuda`

| Export | Declaration | Binding |
| --- | --- | --- |
| `CompositeCudaExecution` | Class | — |
| `CompositeCudaOutputs` | Class | — |
| `CompositeCudaPrepared` | Class | — |
| `CompositeCudaSession` | Class | — |
| `prepare_cuda` | `prepare_cuda(plan: Any, *, context: int \| None=None) -> CompositeCudaPrepared` | — |

### `cugeo.raster._jpeg2000_pool`

| Export | Declaration | Binding |
| --- | --- | --- |
| `Jpeg2000Pool` | Class | — |
| `Jpeg2000PoolInfo` | Class | — |

### `cugeo.raster._layout_cuda`

| Export | Declaration | Binding |
| --- | --- | --- |
| `CudaBipAllocation` | Class | — |
| `CudaBipAllocationInfo` | Class | — |
| `CudaLayoutCopy` | Class | — |
| `CudaLayoutCopyExecution` | Class | — |
| `CudaLayoutCopyReceipt` | Class | — |
| `CudaLayoutCopyResult` | Class | — |

### `cugeo.raster._memory_resource`

| Export | Declaration | Binding |
| --- | --- | --- |
| `MemoryAdmission` | Class | — |
| `MemoryAdmissionInfo` | Class | — |
| `MemoryLease` | Class | — |
| `MemoryResource` | Class | — |
| `MemoryResourceInfo` | Class | — |
| `MemoryResourceKind` | Class | — |
| `RmmResourceInfo` | Class | — |

### `cugeo.raster._sample_minimum_cuda`

| Export | Declaration | Binding |
| --- | --- | --- |
| `SampleMinimumExecution` | Class | — |
| `SampleMinimumPrepared` | Class | — |
| `SampleMinimumReceipt` | Class | — |
| `SampleMinimumSpec` | Class | — |

### `cugeo.raster.crs`

| Export | Declaration | Binding |
| --- | --- | --- |
| `CRS` | Class | `cugeo.proj.crs.CRS` |

### `cugeo.raster.cuda`

| Export | Declaration | Binding |
| --- | --- | --- |
| `CompositeCudaExecution` | Class | `cugeo.raster._composite_cuda.CompositeCudaExecution` |
| `CompositeCudaOutputs` | Class | `cugeo.raster._composite_cuda.CompositeCudaOutputs` |
| `CompositeCudaPrepared` | Class | `cugeo.raster._composite_cuda.CompositeCudaPrepared` |
| `CompositeCudaSession` | Class | `cugeo.raster._composite_cuda.CompositeCudaSession` |
| `CudaBipAllocation` | Class | `cugeo.raster._layout_cuda.CudaBipAllocation` |
| `CudaBipAllocationInfo` | Class | `cugeo.raster._layout_cuda.CudaBipAllocationInfo` |
| `CudaExecution` | Class | `cugeo.raster._operations.warp.CudaExecution` |
| `CudaLayoutCopy` | Class | `cugeo.raster._layout_cuda.CudaLayoutCopy` |
| `CudaLayoutCopyExecution` | Class | `cugeo.raster._layout_cuda.CudaLayoutCopyExecution` |
| `CudaLayoutCopyReceipt` | Class | `cugeo.raster._layout_cuda.CudaLayoutCopyReceipt` |
| `CudaLayoutCopyResult` | Class | `cugeo.raster._layout_cuda.CudaLayoutCopyResult` |
| `CudaOrthorectify` | Class | `cugeo.raster._operations.ortho_cuda.CudaOrthorectify` |
| `CudaOrthorectifyExecution` | Class | `cugeo.raster._operations.ortho_cuda.CudaOrthorectifyExecution` |
| `CudaOrthorectifyGeometry` | Class | `cugeo.raster._operations.ortho_cuda.CudaOrthorectifyGeometry` |
| `CudaReproject` | Class | `cugeo.raster._operations.reproject.CudaReproject` |
| `CudaReprojectExecution` | Class | `cugeo.raster._operations.reproject.CudaReprojectExecution` |
| `CudaWarp` | Class | `cugeo.raster._operations.warp.CudaWarp` |
| `Jpeg2000Pool` | Class | `cugeo.raster._jpeg2000_pool.Jpeg2000Pool` |
| `Jpeg2000PoolInfo` | Class | `cugeo.raster._jpeg2000_pool.Jpeg2000PoolInfo` |
| `MemoryAdmission` | Class | `cugeo.raster._memory_resource.MemoryAdmission` |
| `MemoryAdmissionInfo` | Class | `cugeo.raster._memory_resource.MemoryAdmissionInfo` |
| `MemoryLease` | Class | `cugeo.raster._memory_resource.MemoryLease` |
| `MemoryResource` | Class | `cugeo.raster._memory_resource.MemoryResource` |
| `MemoryResourceInfo` | Class | `cugeo.raster._memory_resource.MemoryResourceInfo` |
| `MemoryResourceKind` | Class | `cugeo.raster._memory_resource.MemoryResourceKind` |
| `RmmResourceInfo` | Class | `cugeo.raster._memory_resource.RmmResourceInfo` |
| `SampleMinimumExecution` | Class | `cugeo.raster._sample_minimum_cuda.SampleMinimumExecution` |
| `SampleMinimumPrepared` | Class | `cugeo.raster._sample_minimum_cuda.SampleMinimumPrepared` |
| `SampleMinimumReceipt` | Class | `cugeo.raster._sample_minimum_cuda.SampleMinimumReceipt` |
| `SampleMinimumSpec` | Class | `cugeo.raster._sample_minimum_cuda.SampleMinimumSpec` |
| `prepare_cuda` | `prepare_cuda(plan: Any, *, context: int \| None=None) -> CompositeCudaPrepared` | `cugeo.raster._composite_cuda.prepare_cuda` |

### `cugeo.raster.diagnostics`

| Export | Declaration | Binding |
| --- | --- | --- |
| `CandidateStatus` | Class | `cugeo.raster._core.CandidateStatus` |
| `CompositePixelStatus` | Class | `cugeo.raster._core.CompositePixelStatus` |
| `CompositeResult` | Class | `cugeo.raster._operations.composite.CompositeResult` |
| `ComputeReceipt` | Class | `cugeo.raster._core.ComputeReceipt` |
| `DatasetReadReceipt` | Class | `cugeo.raster.io._types.DatasetReadReceipt` |
| `IoBackend` | Class | `cugeo.raster._core.IoBackend` |
| `IoStrategy` | Class | `cugeo.raster._core.IoStrategy` |
| `LayoutCopyReceipt` | Class | `cugeo.raster._core.LayoutCopyReceipt` |
| `LayoutCopyResult` | Class | `cugeo.raster._core.LayoutCopyResult` |
| `OrthorectificationReceipt` | Class | `cugeo.raster._facade.OrthorectificationReceipt` |
| `OrthorectifyResult` | Class | `cugeo.raster._operations.ortho_host.OrthorectifyResult` |
| `PixelStatus` | Class | `cugeo.raster._core.PixelStatus` |
| `PreparedLayoutCopyMemory` | Class | `cugeo.raster._core.PreparedLayoutCopyMemory` |
| `PreparedLayoutCopyReceipt` | Class | `cugeo.raster._core.PreparedLayoutCopyReceipt` |
| `PreparedLayoutCopyResult` | Class | `cugeo.raster._core.PreparedLayoutCopyResult` |
| `PreparedLayoutCopyRoute` | Class | `cugeo.raster._core.PreparedLayoutCopyRoute` |
| `ReadBatchPlanInfo` | Class | `cugeo.raster._core.ReadBatchPlanInfo` |
| `ReadBatchReceipt` | Class | `cugeo.raster._core.ReadBatchReceipt` |
| `ReadResult` | Class | `cugeo.raster._core.ReadResult` |
| `ReadWorkerDecision` | Class | `cugeo.raster._core.ReadWorkerDecision` |
| `ReadWorkerSelection` | Class | `cugeo.raster._core.ReadWorkerSelection` |
| `SensorEvaluation` | Class | `cugeo.raster._core.SensorEvaluation` |
| `SensorResult` | Class | `cugeo.raster._core.SensorResult` |
| `WarpResult` | Class | `cugeo.raster.warp.WarpResult` |
| `capabilities` | `capabilities() -> dict[str, Any]` | `cugeo.raster._core.capabilities` |

### `cugeo.raster.enums`

| Export | Declaration | Binding |
| --- | --- | --- |
| `Resampling` | Class | — |
| `TransformMethod` | Class | — |

### `cugeo.raster.errors`

| Export | Declaration | Binding |
| --- | --- | --- |
| `CRSError` | Class | `cugeo.raster._ffi.errors.CRSError` |
| `CugeoRasterError` | Class | `cugeo.raster._ffi.errors.CugeoRasterError` |
| `DatasetIOShapeError` | Class | `cugeo.raster._ffi.errors.DatasetIOShapeError` |
| `DriverCapabilityError` | Class | `cugeo.raster._ffi.errors.DriverCapabilityError` |
| `NodataShadowWarning` | Class | `cugeo.raster._ffi.errors.NodataShadowWarning` |
| `NotGeoreferencedWarning` | Class | `cugeo.raster._ffi.errors.NotGeoreferencedWarning` |
| `RPCError` | Class | `cugeo.raster._ffi.errors.RPCError` |
| `RasterIOError` | Class | `cugeo.raster._ffi.errors.RasterIOError` |
| `RasterioError` | Class | `cugeo.raster._ffi.errors.RasterioError` |
| `RasterioIOError` | Class | `cugeo.raster._ffi.errors.RasterIOError` |
| `ResourceLimitError` | Class | `cugeo.raster._ffi.errors.ResourceLimitError` |
| `UnsupportedError` | Class | `cugeo.raster._ffi.errors.UnsupportedError` |
| `UnsupportedOperation` | Class | `cugeo.raster._ffi.errors.UnsupportedOperation` |
| `WarpOperationError` | Class | `cugeo.raster._ffi.errors.WarpOperationError` |
| `WarpOptionsError` | Class | `cugeo.raster._ffi.errors.WarpOptionsError` |
| `WindowError` | Class | `cugeo.raster._ffi.errors.WindowError` |
| `WindowEvaluationError` | Class | `cugeo.raster._ffi.errors.WindowEvaluationError` |

### `cugeo.raster.extensions.sentinel2`

| Export | Declaration | Binding |
| --- | --- | --- |
| `PhysicalModel` | Imported binding | — |

### `cugeo.raster.extensions.sentinel2.surface_reflectance`

| Export | Declaration | Binding |
| --- | --- | --- |
| `AtmosphericCoefficients` | Imported binding | — |
| `AtmosphericLUT` | Imported binding | — |
| `BandCalibration` | Imported binding | — |
| `RadiativeTerms` | Imported binding | — |
| `Sen2CorLUT` | Imported binding | — |
| `SurfaceFieldSampler` | Imported binding | — |
| `SurfaceGeometryFields` | Imported binding | — |
| `SurfaceGeometryPlan` | Imported binding | — |
| `SurfaceGeometryPrepared` | Imported binding | — |
| `VisibilityResult` | Imported binding | — |
| `compose_surface_geometry` | Imported binding | — |
| `correct_surface` | Imported binding | — |
| `correction_workspace_bytes` | Imported binding | — |
| `encode_l2a` | Imported binding | — |
| `l1b_to_reflectance` | Imported binding | — |
| `quality_validity` | Imported binding | — |
| `read_sen2cor_lut` | Imported binding | — |
| `retrieve_visibility` | Imported binding | — |
| `source_illumination` | Imported binding | — |
| `source_illumination_workspace_bytes` | Imported binding | — |
| `terrain_coefficients` | Imported binding | — |
| `terrain_illumination` | Imported binding | — |
| `toa_to_surface` | Imported binding | — |
| `visibility_workspace_bytes` | Imported binding | — |

### `cugeo.raster.geolocation`

| Export | Declaration | Binding |
| --- | --- | --- |
| `GeolocationGrid` | Class | — |

### `cugeo.raster.io`

| Export | Declaration | Binding |
| --- | --- | --- |
| `Affine` | Imported binding | `affine.Affine` |
| `Band` | Class | `cugeo.raster.io._band.Band` |
| `BandInfo` | Class | `cugeo.raster.io._types.BandInfo` |
| `BoundingBox` | Class | `cugeo.raster.io._values.BoundingBox` |
| `CRS` | Class | `cugeo.proj.crs.CRS` |
| `ChipBatch` | Class | `cugeo.raster.io._types.ChipBatch` |
| `ColorInterp` | Class | `cugeo.raster.io._values.ColorInterp` |
| `DType` | Class | `cugeo.raster.io._types.DType` |
| `DatasetInfo` | Class | `cugeo.raster.io._types.DatasetInfo` |
| `DatasetReadPending` | Class | `cugeo.raster.io._jpeg2000_queue.DatasetReadPending` |
| `DatasetReadReceipt` | Class | `cugeo.raster.io._types.DatasetReadReceipt` |
| `DatasetReader` | Class | `cugeo.raster.io._reader.DatasetReader` |
| `DatasetWriteBudget` | Class | `cugeo.raster.io._types.DatasetWriteBudget` |
| `DatasetWriteReceipt` | Class | `cugeo.raster.io._types.DatasetWriteReceipt` |
| `DatasetWriter` | Class | `cugeo.raster.io._writer.DatasetWriter` |
| `GdsReadReceipt` | Class | `cugeo.raster.io.gds.GdsReadReceipt` |
| `GdsReadResult` | Class | `cugeo.raster.io.gds.GdsReadResult` |
| `Georeference` | Class | `cugeo.raster.io._types.Georeference` |
| `ImageInfo` | Class | `cugeo.raster.io._types.ImageInfo` |
| `IoBackend` | Class | `cugeo.raster._core.IoBackend` |
| `IoStrategy` | Class | `cugeo.raster._core.IoStrategy` |
| `Layout` | Class | `cugeo.raster.io._types.Layout` |
| `MaskFlags` | Class | `cugeo.raster.io._types.MaskFlags` |
| `MetadataCatalog` | Class | `cugeo.raster.io._types.MetadataCatalog` |
| `MetadataDomain` | Class | `cugeo.raster.io._types.MetadataDomain` |
| `MetadataItem` | Class | `cugeo.raster.io._types.MetadataItem` |
| `MetadataStatus` | Class | `cugeo.raster.io._types.MetadataStatus` |
| `MetadataValue` | Class | `cugeo.raster.io._types.MetadataValue` |
| `OverviewPolicy` | Class | `cugeo.raster.io._types.OverviewPolicy` |
| `Profile` | Class | `cugeo.raster.io._values.Profile` |
| `RasterWriteProfile` | Class | `cugeo.raster.io._types.RasterWriteProfile` |
| `ReadBackendPolicy` | Class | `cugeo.raster._core.ReadBackendPolicy` |
| `ReadBatch` | Class | `cugeo.raster._core.ReadBatch` |
| `ReadBatchCompletion` | Class | `cugeo.raster._core.ReadBatchCompletion` |
| `ReadBatchError` | Class | `cugeo.raster._ffi.errors.ReadBatchError` |
| `ReadBatchMemoryResource` | Class | `cugeo.raster._core.ReadBatchMemoryResource` |
| `ReadBatchPlan` | Class | `cugeo.raster._operations.io.ReadBatchPlan` |
| `ReadBatchPlanInfo` | Class | `cugeo.raster._core.ReadBatchPlanInfo` |
| `ReadBatchReceipt` | Class | `cugeo.raster._core.ReadBatchReceipt` |
| `ReadCancellation` | Class | `cugeo.raster._operations.io.ReadCancellation` |
| `ReadPolicy` | Class | `cugeo.raster._core.ReadPolicy` |
| `ReadRequest` | Class | `cugeo.raster._core.ReadRequest` |
| `ReadRequestStatus` | Class | `cugeo.raster._core.ReadStatus` |
| `ReadResult` | Class | `cugeo.raster._core.ReadResult` |
| `ReadStatus` | Class | `cugeo.raster._core.ReadStatus` |
| `ReadWorkerDecision` | Class | `cugeo.raster._core.ReadWorkerDecision` |
| `ReadWorkerSelection` | Class | `cugeo.raster._core.ReadWorkerSelection` |
| `Sentinel2AssetDescriptor` | Class | `cugeo.raster.io.sentinel2.Sentinel2AssetDescriptor` |
| `Sentinel2AssetKind` | Class | `cugeo.raster.io.sentinel2.Sentinel2AssetKind` |
| `Sentinel2AssetMetadata` | Class | `cugeo.raster.io.sentinel2.Sentinel2AssetMetadata` |
| `Sentinel2Band` | Class | `cugeo.raster.io.sentinel2.Sentinel2Band` |
| `Sentinel2Conversion` | Class | `cugeo.raster.io.sentinel2.Sentinel2Conversion` |
| `Sentinel2Product` | Class | `cugeo.raster.io.sentinel2.Sentinel2Product` |
| `Sentinel2Radiometry` | Class | `cugeo.raster.io.sentinel2.Sentinel2Radiometry` |
| `Sentinel2Reader` | Class | `cugeo.raster.io.sentinel2.Sentinel2Reader` |
| `Sentinel2SourceOffset` | Class | `cugeo.raster.io.sentinel2.Sentinel2SourceOffset` |
| `Sentinel2SourceOffsetState` | Class | `cugeo.raster.io.sentinel2.Sentinel2SourceOffsetState` |
| `band` | `band(ds, bidx)` | `cugeo.raster.io._band.band` |
| `gds` | Module | — |
| `jpeg2000` | Module | — |
| `nvimagecodec` | Module | — |
| `nvtiff` | Module | — |
| `open` | `open(path: os.PathLike[str] \| str, mode: str='r', *, cache_bytes: int=0, profile: RasterWriteProfile \| Mapping \| None=None, **creation) -> Any` | `cugeo.raster.io._reader.open` |

### `cugeo.raster.io.gds`

| Export | Declaration | Binding |
| --- | --- | --- |
| `GdsReadReceipt` | Class | — |
| `GdsReadResult` | Class | — |
| `read_tile_into` | `read_tile_into(dataset: Any, destination: Any, *, window: Any, image: int=0) -> GdsReadResult` | — |

### `cugeo.raster.io.jpeg2000`

| Export | Declaration | Binding |
| --- | --- | --- |
| `Jpeg2000AffineExecution` | Class | `cugeo.raster.io._jpeg2000_prepared.Jpeg2000AffineExecution` |
| `Jpeg2000AffinePrepared` | Class | `cugeo.raster.io._jpeg2000_prepared.Jpeg2000AffinePrepared` |
| `Jpeg2000BandMetadata` | Class | — |
| `Jpeg2000BatchReceipt` | Class | — |
| `Jpeg2000Execution` | Class | `cugeo.raster.io._jpeg2000_prepared.Jpeg2000Execution` |
| `Jpeg2000Info` | Class | — |
| `Jpeg2000Prepared` | Class | `cugeo.raster.io._jpeg2000_prepared.Jpeg2000Prepared` |
| `Jpeg2000RejectedError` | Class | `cugeo.raster._ffi.errors.Jpeg2000RejectedError` |
| `Jpeg2000RejectionReason` | Class | — |
| `Jpeg2000RejectionReceipt` | Class | — |
| `Jpeg2000Source` | Class | — |
| `PendingBatch` | Class | — |

### `cugeo.raster.io.nvcomp`

| Export | Declaration | Binding |
| --- | --- | --- |
| `DeflateTiffIntegrityError` | Class | — |
| `DeflateTiffPending` | Class | — |
| `DeflateTiffReader` | Class | — |
| `DeflateTiffReceipt` | Class | — |
| `DeflateTiffRequest` | Class | — |
| `DeflateTiffResult` | Class | — |
| `DeflateTiffStatus` | Class | — |

### `cugeo.raster.io.nvimagecodec`

| Export | Declaration | Binding |
| --- | --- | --- |
| `NvImageCodecExecution` | Class | `cugeo.raster._operations.codec_handles.NvImageCodecExecution` |

### `cugeo.raster.io.nvtiff`

| Export | Declaration | Binding |
| --- | --- | --- |
| `DeviceReadDestinationSpec` | Class | — |
| `DeviceReadExecution` | Class | — |
| `DeviceReadPlan` | Class | — |
| `DeviceReadPlanInfo` | Class | — |
| `DeviceReadPool` | Class | — |
| `DeviceReadPoolInfo` | Class | — |
| `DeviceReadPoolMember` | Class | — |
| `DeviceReadPoolPolicy` | Class | — |
| `DeviceReadPoolReceipt` | Class | — |
| `DeviceReadPrepareReceipt` | Class | — |
| `DeviceReadPrepared` | Class | — |
| `DeviceReadReceipt` | Class | — |
| `DeviceReadRequest` | Class | — |
| `DeviceReadRequestSpec` | Class | — |
| `DeviceReadResult` | Class | — |
| `DeviceReadStatus` | Class | — |
| `DeviceReadSubmissionError` | Class | `cugeo.raster._ffi.errors.DeviceReadSubmissionError` |
| `NvTiffExecution` | Class | `cugeo.raster._operations.codec_handles.NvTiffExecution` |
| `NvTiffPrepared` | Class | `cugeo.raster._operations.codec_handles.NvTiffPrepared` |
| `configure_default_pool` | `configure_default_pool(*, device_resource: MemoryResource, pinned_resource: MemoryResource, slots: int=1) -> None` | — |
| `plan_device_reads` | `plan_device_reads(dataset: Any, specifications: Sequence[DeviceReadRequestSpec], *, backend: str='nvtiff') -> DeviceReadPlan` | — |
| `shutdown_default_pool` | `shutdown_default_pool() -> None` | — |
| `trim_default_pool` | `trim_default_pool() -> None` | — |

### `cugeo.raster.lowlevel`

| Export | Declaration | Binding |
| --- | --- | --- |
| `AffineWarp` | Class | `cugeo.raster._operations.warp.AffineWarp` |
| `Composite` | Class | `cugeo.raster._operations.composite.Composite` |
| `CompositeHostSession` | Class | `cugeo.raster._operations.composite.CompositeHostSession` |
| `CorrectedRPCTransformer` | Class | `cugeo.raster._rpc_transform.CorrectedRPCTransformer` |
| `CudaBipAllocation` | Class | `cugeo.raster._layout_cuda.CudaBipAllocation` |
| `CudaExecution` | Class | `cugeo.raster._operations.warp.CudaExecution` |
| `CudaLayoutCopy` | Class | `cugeo.raster._layout_cuda.CudaLayoutCopy` |
| `CudaLayoutCopyExecution` | Class | `cugeo.raster._layout_cuda.CudaLayoutCopyExecution` |
| `CugeoRasterError` | Class | `cugeo.raster._ffi.errors.CugeoRasterError` |
| `NvImageCodecExecution` | Class | `cugeo.raster._operations.codec_handles.NvImageCodecExecution` |
| `NvTiffExecution` | Class | `cugeo.raster._operations.codec_handles.NvTiffExecution` |
| `NvTiffPrepared` | Class | `cugeo.raster._operations.codec_handles.NvTiffPrepared` |
| `Orthorectify` | Class | `cugeo.raster._operations.ortho_host.Orthorectify` |
| `OrthorectifyCancellation` | Class | `cugeo.raster._operations.ortho_file.OrthorectifyCancellation` |
| `OrthorectifyFileError` | Class | `cugeo.raster._ffi.errors.OrthorectifyFileError` |
| `OrthorectifyFileExecution` | Class | `cugeo.raster._operations.ortho_file.OrthorectifyFileExecution` |
| `OrthorectifyFilePlan` | Class | `cugeo.raster._operations.ortho_file.OrthorectifyFilePlan` |
| `OrthorectifyGeometry` | Class | `cugeo.raster._operations.ortho_host.OrthorectifyGeometry` |
| `OrthorectifyHostBuffers` | Class | `cugeo.raster._operations.ortho_file.OrthorectifyHostBuffers` |
| `PreparedLayoutCopy` | Class | `cugeo.raster._operations.memory.PreparedLayoutCopy` |
| `PreparedLayoutCopyPolicy` | Class | `cugeo.raster._core.PreparedLayoutCopyPolicy` |
| `RasterSource` | Class | `cugeo.raster._operations.io.RasterSource` |
| `ReadBackendPolicy` | Class | `cugeo.raster._core.ReadBackendPolicy` |
| `ReadBatch` | Class | `cugeo.raster._core.ReadBatch` |
| `ReadBatchCompletion` | Class | `cugeo.raster._core.ReadBatchCompletion` |
| `ReadBatchError` | Class | `cugeo.raster._ffi.errors.ReadBatchError` |
| `ReadBatchMemoryResource` | Class | `cugeo.raster._core.ReadBatchMemoryResource` |
| `ReadBatchPlan` | Class | `cugeo.raster._operations.io.ReadBatchPlan` |
| `ReadCancellation` | Class | `cugeo.raster._operations.io.ReadCancellation` |
| `ReadPolicy` | Class | `cugeo.raster._core.ReadPolicy` |
| `ReadRequest` | Class | `cugeo.raster._core.ReadRequest` |
| `ReadRequestStatus` | Class | `cugeo.raster._core.ReadStatus` |
| `ReadStatus` | Class | `cugeo.raster._core.ReadStatus` |
| `ReadWorkerDecision` | Class | `cugeo.raster._core.ReadWorkerDecision` |
| `ReadWorkerSelection` | Class | `cugeo.raster._core.ReadWorkerSelection` |
| `Reducer` | Class | `cugeo.raster._operations.composite.Reducer` |
| `Reproject` | Class | `cugeo.raster._operations.reproject.Reproject` |
| `RpcModel` | Class | `cugeo.raster._core.RpcModel` |
| `RpcUncertaintyCause` | Class | `cugeo.raster._rpc_uncertainty.RpcUncertaintyCause` |
| `RpcUncertaintyResult` | Class | `cugeo.raster._rpc_uncertainty.RpcUncertaintyResult` |
| `RpcUncertaintyStatus` | Class | `cugeo.raster._rpc_uncertainty.RpcUncertaintyStatus` |
| `Terrain` | Class | `cugeo.raster._operations.ortho_host.Terrain` |
| `UnsupportedError` | Class | `cugeo.raster._ffi.errors.UnsupportedError` |
| `Window` | Class | `cugeo.raster.windows.Window` |
| `copy_layout` | `copy_layout(source: Any, *, out: Any \| None=None) -> LayoutCopyResult` | `cugeo.raster._core.copy_layout` |

### `cugeo.raster.rpc`

| Export | Declaration | Binding |
| --- | --- | --- |
| `RPC` | Class | — |

### `cugeo.raster.transform`

| Export | Declaration | Binding |
| --- | --- | --- |
| `Affine` | Imported binding | `affine.Affine` |
| `AffineTransformer` | Class | — |
| `RPCTransformer` | Class | `cugeo.raster._rpc_transform.RPCTransformer` |
| `array_bounds` | `array_bounds(height, width, transform)` | — |
| `from_bounds` | `from_bounds(west, south, east, north, width, height)` | — |
| `from_origin` | `from_origin(west, north, xsize, ysize)` | — |
| `get_transformer` | `get_transformer(transform, **rpc_options)` | — |
| `rowcol` | `rowcol(transform, xs, ys, zs=None, op=None, **rpc_options)` | — |
| `xy` | `xy(transform, rows, cols, zs=None, offset='center', **rpc_options)` | — |

### `cugeo.raster.warp`

| Export | Declaration | Binding |
| --- | --- | --- |
| `WarpResult` | Class | — |
| `aligned_target` | `aligned_target(transform, width, height, resolution)` | `cugeo.raster._grid.aligned_target` |
| `calculate_default_transform` | `calculate_default_transform(src_crs, dst_crs, width, height, left=None, bottom=None, right=None, top=None, gcps=None, rpcs=None, resolution=None, dst_width=None, dst_height=None, src_geoloc_array=None, *, context=None, stream=None, **kwargs)` | `cugeo.raster._grid.calculate_default_transform` |
| `reproject` | `reproject(source, destination=None, src_transform=None, gcps=None, rpcs=None, src_crs=None, src_nodata=None, dst_transform=None, dst_crs=None, dst_nodata=None, dst_resolution=None, src_alpha=0, dst_alpha=0, masked=False, resampling=Resampling.nearest, num_threads=1, init_dest_nodata=True, warp_mem_limit=0, src_geoloc_array=None, *, stream=None, return_status=False, return_receipt=False, **kwargs)` | — |
| `transform_bounds` | `transform_bounds(src_crs, dst_crs, left, bottom, right, top, densify_pts=21)` | `cugeo.raster._grid.transform_bounds` |

### `cugeo.raster.windows`

| Export | Declaration | Binding |
| --- | --- | --- |
| `Window` | Class | — |
| `bounds` | `bounds(window, transform, height=0, width=0)` | — |
| `crop` | `crop(window, height, width)` | — |
| `transform` | `transform(window, transform)` | — |

## Generated direct class declarations

These entries list public methods declared on the class. Source signatures may show a receiver parameter. Inherited methods and generated constructors follow the class or external binding named in the export index.

### `cugeo.raster.CRS`

- `__init__(self, initialdata=None, **kwargs)`
- `from_epsg(cls, code)`
- `from_authority(cls, auth_name, code)`
- `from_wkt(cls, wkt)`
- `from_proj4(cls, text)`
- `from_dict(cls, initialdata=None, **kwargs)`
- `from_string(cls, text)`
- `from_user_input(cls, value, *, memory_budget_bytes=None, retained_input_bytes=0)`
- `memory_info — property`
- `name — property`
- `type_name — property`
- `axis_info — property`
- `is_geographic — property`
- `is_projected — property`
- `linear_units — property`
- `linear_units_factor — property`
- `units_factor — property`
- `sub_crs_list — property`
- `source_crs — property`
- `target_crs — property`
- `to_authority(self, confidence_threshold=70)`
- `to_epsg(self, confidence_threshold=70)`
- `to_wkt(self, version=None)`
- `to_wkt_into(self, buffer=None, *, version=None) -> int`
- `wkt — property`
- `to_dict(self, projjson=False)`
- `to_proj4(self)`
- `to_string(self)`
- `equals(self, other)`
- `runtime_info(self)`

### `cugeo.raster.CugeoRasterError`

- `__init__(self, *args: Any, code: int \| None=None, context: Mapping[str, Any] \| None=None) -> None`

### `cugeo.raster.DatasetReadPending`

- `__init__(self, future: Future, group: QueueGroup) -> None`
- `closed — property`
- `query(self) -> bool`
- `complete(self) -> tuple[Any, Any]`
- `close(self) -> None`

### `cugeo.raster.DatasetReader`

- `__init__(self, path: os.PathLike[str] \| str, *, cache_bytes: int=0) -> None`
- `sentinel2_asset — property`
- `closed — property`
- `name — property`
- `mode — property`
- `metadata — property`
- `window_transform(self, window) -> Affine`
- `window_bounds(self, window)`
- `xy(self, row, col, z=None, offset='center', transform_method=TransformMethod.affine, **rpc_options)`
- `index(self, x, y, z=None, op=None, transform_method=TransformMethod.affine, **rpc_options)`
- `sample(self, xy, indexes=None, masked=False, *, stream=None)`
- `driver — property`
- `width — property`
- `height — property`
- `count — property`
- `dtypes — property`
- `shape — property`
- `indexes — property`
- `crs — property`
- `transform — property`
- `bounds — property`
- `res — property`
- `nodatavals — property`
- `nodata — property`
- `scales — property`
- `offsets — property`
- `descriptions — property`
- `units — property`
- `colorinterp — property`
- `block_shapes — property`
- `meta — property`
- `profile — property`
- `radiometry — property`
- `rpcs — property`
- `tags(self, bidx: int=0, ns: str \| None=None) -> dict[str, str]`
- `tag_namespaces(self, bidx: int=0) -> list[str]`
- `refresh(self) -> DatasetInfo`
- `submit(self, indexes: int=1, *, out: Any, stream: int \| Any=None, out_dtype: Any \| None=None, decoder_slots: int \| str='auto', jpeg2000_pool: Any \| None=None, max_compressed_bytes: int=256 * 1024 * 1024) -> Any`
- `read(self, indexes: int \| Sequence[int] \| None=None, window: _core.Window \| Sequence[Sequence[float \| None] \| slice] \| None=None, out: Any \| None=None, *, out_shape: Sequence[int] \| None=None, out_dtype: Any \| None=None, boundless: bool=False, fill_value: float \| None=None, masked: bool=False, resampling: Resampling=Resampling.nearest, overview_policy: str \| OverviewPolicy=OverviewPolicy.AUTO, image: int=0, policy: _core.ReadPolicy \| None=None, memory_budget_bytes: int \| None=None, backend: str \| _core.ReadBackendPolicy \| None=None, allow_sub_batches: bool \| None=None, max_workers: int \| None=None, cancellation: _core.ReadCancellation \| None=None, stream: int \| Any \| None=None, context: int \| Any \| None=None, max_compressed_bytes: int \| None=None, device_scratch_bytes: int \| None=None, pinned_scratch_bytes: int \| None=None, decoder_partitions: int \| str='auto', discard_levels: int \| None=None, jpeg2000_pool: Any \| None=None, return_receipt: bool=False) -> Any`
- `mask_flag_enums — property`
- `read_masks(self, indexes=None, out=None, out_shape=None, window=None, boundless=False, resampling=Resampling.nearest, *, overview_policy=OverviewPolicy.AUTO, image=0, policy=None, memory_budget_bytes=None, backend=None, allow_sub_batches=None, max_workers=None, cancellation=None, stream=None, context=None, return_receipt=False, discard_levels=None, max_compressed_bytes=None, device_scratch_bytes=None, pinned_scratch_bytes=None, decoder_partitions='auto', jpeg2000_pool=None)`
- `dataset_mask(self, out=None, out_shape=None, window=None, boundless=False, resampling=Resampling.nearest, *, overview_policy=OverviewPolicy.AUTO, image=0, policy=None, memory_budget_bytes=None, backend=None, allow_sub_batches=None, max_workers=None, cancellation=None, stream=None, context=None, return_receipt=False, discard_levels=None, max_compressed_bytes=None, device_scratch_bytes=None, pinned_scratch_bytes=None, decoder_partitions='auto', jpeg2000_pool=None)`
- `iter_chips(self, chip_size: int \| Sequence[int]=256, *, indexes: int \| Sequence[int] \| None=None, out_dtype: Any \| None=None, batch_size: int=128, decode_tiles: int=128, memory_budget_bytes: int \| None=None, jpeg2000_pool: Any \| None=None, stream: int \| Any \| None=None) -> Iterator[ChipBatch]`
- `submit_many(self, requests: Sequence[_core.ReadRequest \| _core.Window], *, out: Any \| None=None, out_dtype: Any \| None=None, indexes: int \| Sequence[int] \| None=None, stream: int \| Any \| None=None, context: int \| Any \| None=None, backend: str \| None=None, max_workers: int \| None=None, max_compressed_bytes: int \| None=None, device_scratch_bytes: int \| None=None, pinned_scratch_bytes: int \| None=None, jpeg2000_pool: Any \| None=None) -> Any`
- `read_many(self, requests: Sequence[_core.ReadRequest \| _core.Window] \| _core.ReadBatchPlan, *, out: Any \| None=None, out_dtype: Any \| None=None, indexes: int \| Sequence[int] \| None=None, policy: _core.ReadPolicy \| None=None, memory_budget_bytes: int \| None=None, backend: str \| _core.ReadBackendPolicy \| None=None, allow_sub_batches: bool \| None=None, max_workers: int \| None=None, cancellation: _core.ReadCancellation \| None=None, stream: int \| Any \| None=None, context: int \| Any \| None=None, max_compressed_bytes: int \| None=None, device_scratch_bytes: int \| None=None, pinned_scratch_bytes: int \| None=None, jpeg2000_pool: Any \| None=None, return_receipt: bool=False, _submit: bool=False) -> Any`
- `plan_reads(self, requests: Sequence[_core.ReadRequest \| _core.Window], *, out: Sequence[Any] \| None=None, out_dtype: Any \| None=None, indexes: int \| Sequence[int] \| None=None, policy: _core.ReadPolicy \| None=None, memory_budget_bytes: int \| None=None, backend: str \| _core.ReadBackendPolicy \| None=None, allow_sub_batches: bool \| None=None, max_workers: int \| None=None) -> _core.ReadBatchPlan`
- `close(self) -> None`

### `cugeo.raster.DatasetWriter`

- `__init__(self, path: os.PathLike[str] \| str, *, profile: RasterWriteProfile \| Mapping \| None=None, **creation)`
- `closed — property`
- `name — property`
- `mode — property`
- `profile — property`
- `tags(self, bidx=0, ns=None)`
- `tag_namespaces(self, bidx=0)`
- `width — property`
- `height — property`
- `count — property`
- `indexes — property`
- `shape — property`
- `dtypes — property`
- `driver — property`
- `meta — property`
- `receipt — property`
- `budget — property`
- `write(self, source, indexes=None, window=None, *, stream=None, masked=False)`
- `close(self)`
- `abort(self)`
- `read(self, *args, **kwargs)`
- `read_masks(self, *args, **kwargs)`
- `dataset_mask(self, *args, **kwargs)`
- `write_mask(self, mask, window=None, *, stream=None)`
- `update_tags(self, *args, **kwargs)`
- `set_band_description(self, *args, **kwargs)`
- `set_band_unit(self, *args, **kwargs)`
- `nodata — property`
- `nodata(self, value)`
- `crs — property`
- `crs(self, value)`
- `transform — property`
- `transform(self, value)`
- `scales — property`
- `scales(self, value)`
- `offsets — property`
- `offsets(self, value)`
- `colorinterp — property`
- `colorinterp(self, value)`
- `descriptions — property`
- `descriptions(self, value)`
- `units — property`
- `units(self, value)`

### `cugeo.raster.OrthorectificationPlan`

- `__init__(self, sensor: RpcModel, terrain: Terrain, *, source_shape: Sequence[int], destination_shape: Sequence[int], dtype: Any, destination_transform: Affine, destination_crs: Any, resampling: Resampling=Resampling.bilinear, source_nodata: float \| None=None, output_fill: float=0.0, terrain_vertical_crs: Any \| None=None, terrain_grid_directory: os.PathLike[str] \| str \| None=None, terrain_coordinate_epoch: float \| None=None) -> None`
- `explain(self) -> dict[str, Any]`
- `scratch_layout(self, tile: Sequence[int] \| None=None) -> dict[str, int]`
- `plan_geometry(self, dem: Any, *, tile: Sequence[int] \| None=None, terrain_origin: tuple[int, int]=(0, 0), terrain_validity: Any \| None=None, scratch: Any \| None=None) -> OrthorectifyGeometry`
- `warp(self, source: Any, dem: Any, *, source_validity: Any \| None=None, terrain_validity: Any \| None=None, return_status: bool=False, return_provenance: bool=False) -> Any`
- `prepare_cuda(self, *, context: int \| None=None, maximum_pixels: int \| None=None) -> 'CudaOrthorectify'`
- `file_plan(self, image_path: os.PathLike[str] \| str, dem_path: os.PathLike[str] \| str, **options: Any) -> 'OrthorectifyFilePlan'`
- `close(self) -> None`

### `cugeo.raster.Profile`

- `__init__(self, data=(), **kwds)`

### `cugeo.raster.Reducer`

- `__init__(self, kind: str, bands: int \| None=None, dtype: Any \| None=None, *, fill: float=0, accumulation: str='float64', output: str='native', variance: str='population', direction: str='min', qa: str='min', score: str='max', metric: str='min', tie_break: Sequence[str]=('earlier', 'lower_ordinal', 'scene_id'), quantile: float=0.5, target_timestamp: int \| None=None, provenance: bool=False, selected_key: bool=False, uncertainty: bool=False) -> None`
- `first_valid(cls, bands: int \| None=None, dtype: Any \| None=None, **options: Any) -> 'Reducer'`
- `last_valid(cls, bands: int \| None=None, dtype: Any \| None=None, **options: Any) -> 'Reducer'`
- `minimum(cls, bands: int \| None=None, dtype: Any \| None=None, **options: Any) -> 'Reducer'`
- `maximum(cls, bands: int \| None=None, dtype: Any \| None=None, **options: Any) -> 'Reducer'`
- `sum(cls, bands: int \| None=None, dtype: Any \| None=None, *, accumulation: str='auto', output: str='native', **options: Any) -> 'Reducer'`
- `count(cls, bands: int \| None=None, dtype: Any \| None=None, *, output: str='native', **options: Any) -> 'Reducer'`
- `mean(cls, bands: int \| None=None, dtype: Any \| None=None, *, accumulation: str='auto', output: str='float64', **options: Any) -> 'Reducer'`
- `variance(cls, bands: int \| None=None, dtype: Any \| None=None, *, mode: str='population', output: str='float64', uncertainty: bool=False, **options: Any) -> 'Reducer'`
- `standard_deviation(cls, bands: int \| None=None, dtype: Any \| None=None, *, mode: str='population', output: str='float64', uncertainty: bool=False, **options: Any) -> 'Reducer'`
- `argmin(cls, bands: int \| None=None, dtype: Any \| None=None, *, provenance: bool=False, selected_key: bool=False, **options: Any) -> 'Reducer'`
- `argmax(cls, bands: int \| None=None, dtype: Any \| None=None, *, provenance: bool=False, selected_key: bool=False, **options: Any) -> 'Reducer'`
- `best_pixel(cls, bands: int \| None=None, dtype: Any \| None=None, *, quality: str='max', qa: str='min', metric: str='min', provenance: bool=False, selected_key: bool=False, **options: Any) -> 'Reducer'`
- `maximum_index(cls, bands: int \| None=None, dtype: Any \| None=None, *, provenance: bool=False, selected_key: bool=False, **options: Any) -> 'Reducer'`
- `exact_quantile(cls, dtype: Any \| None=None, *, quantile: float=0.5, output: str='float64', selected_key: bool=False, **options: Any) -> 'Reducer'`
- `medoid(cls, bands: int \| None=None, dtype: Any \| None=None, *, provenance: bool=False, selected_key: bool=False, **options: Any) -> 'Reducer'`
- `gap_fill(cls, bands: int \| None=None, dtype: Any \| None=None, *, direction: str='min', target_timestamp: int \| None=None, provenance: bool=False, selected_key: bool=False, **options: Any) -> 'Reducer'`
- `passes — property`
- `explain(self) -> dict[str, Any]`
- `close(self) -> None`

### `cugeo.raster.Sentinel2Product`

- `__init__(self, path: os.PathLike[str] \| str) -> None`
- `assets — property`
- `open_asset(self, kind: Sentinel2AssetKind \| str, *, resolution_metres: int \| None=None) -> Any`
- `crs — property`
- `metadata_catalog — property`
- `subdatasets — property`
- `tags(self, ns: str \| None=None) -> dict[str, str]`
- `missing_spectral_assets — property`
- `open_band(self, name: str, *, resolution_metres: int \| None=None) -> Any`
- `open_bands(self, names: Sequence[str], *, resolution_metres: int \| None=None) -> Sentinel2Reader`
- `closed — property`
- `close(self) -> None`

### `cugeo.raster.Sentinel2Radiometry`

- `crs — property`
- `tags(self) -> dict[str, str]`

### `cugeo.raster.TemporalComposite`

- `__init__(self, output: Sequence[int] \| Mapping[str, Any], *, bands: int \| None=None, dtype: Any \| None=None, reducer: Reducer, transform: Affine=Affine.identity(), epsg: int \| None=None, memory_budget: int \| None=None, provenance: bool \| None=None, selected_key: bool \| None=None, uncertainty: bool \| None=None, retain_upstream_failures: bool=True) -> None`
- `explain(self) -> dict[str, Any]`
- `dispatch_plan(self) -> dict[str, Any]`
- `state_layout(self, tile: tuple[int, int, int, int] \| None=None) -> dict[str, int]`
- `state_bytes(self, tile: tuple[int, int, int, int] \| None=None) -> int`
- `tiles(self, *, preferred_shape: tuple[int, int]=(1024, 1024), memory_budget: int) -> dict[str, Any]`
- `host_session(self, tile: tuple[int, int, int, int] \| None=None, *, workspace: Any \| None=None) -> 'CompositeHostSession'`
- `compose(self, observations: Any, tile: tuple[int, int, int, int] \| None=None, *, workspace: Any \| None=None) -> CompositeResult`
- `close(self) -> None`

### `cugeo.raster._composite_cuda.CompositeCudaExecution`

- `__init__(self, execution: ct.c_void_p, outputs: CompositeCudaOutputs, transient_owners: tuple[Any, ...]) -> None`
- `query(self) -> bool`
- `wait(self) -> CompositeCudaOutputs`
- `receipt_v2(self) -> dict[str, Any]`
- `close(self) -> None`

### `cugeo.raster._composite_cuda.CompositeCudaPrepared`

- `__init__(self, plan: Any, *, context: int \| None=None) -> None`
- `state_layout(self, tile: Sequence[int] \| None=None) -> dict[str, int]`
- `begin(self, state: Any, *, stream: int \| Any=None, tile: Sequence[int] \| None=None, scratch: Any \| None=None) -> 'CompositeCudaSession'`
- `close(self) -> None`

### `cugeo.raster._composite_cuda.CompositeCudaSession`

- `__init__(self, handle: ct.c_void_p, prepared: CompositeCudaPrepared, tile: _CudaTileV1, state: Any, scratch: Any \| None, stream_owner: Any, stream: int) -> None`
- `accumulate(self, data: Any, *, validity: Any \| None=None, status: Any \| None=None, quality: Any \| None=None, index: Any \| None=None, key: Any \| None=None, qa_class: Any \| None=None, score: Any \| None=None, metric: Any \| None=None, scene_id: int, timestamp: Any=0, source_ordinal: int \| None=None, ordinal: int \| None=None, replay_digest: bytes \| bytearray \| memoryview \| Sequence[int] \| None=None) -> None`
- `next_pass(self) -> None`
- `status(self) -> dict[str, int \| str]`
- `receipt_v2(self) -> dict[str, Any]`
- `finalize_into(self, data: Any, validity: Any, status: Any, count: Any, *, scene_id: Any \| None=None, timestamp: Any \| None=None, scene_ordinal: Any \| None=None, selected_key: Any \| None=None, uncertainty: Any \| None=None) -> 'CompositeCudaExecution'`
- `cancel(self) -> dict[str, int \| str]`
- `close(self) -> None`

### `cugeo.raster._jpeg2000_pool.Jpeg2000Pool`

- `__init__(self, handle: ct.c_void_p) -> None`
- `create(cls, *, context: int, device_resource: MemoryResource, pinned_resource: MemoryResource, decoder_lanes: int \| str='auto', arena_capacity_bytes: int \| None=None, admission: MemoryAdmission \| None=None) -> Jpeg2000Pool \| None`
- `configure_default(cls, *, context: int, device_resource: MemoryResource, pinned_resource: MemoryResource, decoder_lanes: int \| str='auto', arena_capacity_bytes: int \| None=None, admission: MemoryAdmission \| None=None) -> None`
- `lookup_default(cls) -> Jpeg2000Pool \| None`
- `shutdown_default() -> None`
- `clone(self) -> Jpeg2000Pool`
- `info(self) -> Jpeg2000PoolInfo`
- `trim(self) -> None`
- `shutdown(self) -> None`
- `close(self) -> None`
- `closed — property`

### `cugeo.raster._layout_cuda.CudaBipAllocation`

- `__init__(self, handle: ct.c_void_p, info: _CudaBipAllocationInfoV1, dtype: Any) -> None`
- `close(self) -> None`

### `cugeo.raster._layout_cuda.CudaLayoutCopy`

- `__init__(self, shape: tuple[int, int, int], dtype: Any, *, context: int \| None=None, indexes: Any=None) -> None`
- `allocate_bip(self, *, row_pitch_alignment_bytes: int=128, capacity_bytes: int) -> CudaBipAllocation`
- `enqueue(self, source: Any, *, out: Any, stream: int \| Any=None) -> 'CudaLayoutCopyExecution'`
- `close(self) -> None`

### `cugeo.raster._layout_cuda.CudaLayoutCopyExecution`

- `__init__(self, execution: ct.c_void_p, prepared: CudaLayoutCopy, source: Any, destination: Any, stream: Any, lease_token: object) -> None`
- `receipt — property`
- `query(self) -> bool`
- `wait(self) -> CudaLayoutCopyResult`
- `close(self) -> None`

### `cugeo.raster._memory_resource.MemoryAdmission`

- `__init__(self, capacity_bytes: int, record_capacity: int) -> None`
- `try_admit(self, bytes: int, alignment_bytes: int=1) -> MemoryLease \| None`
- `info(self) -> MemoryAdmissionInfo`
- `close(self) -> None`

### `cugeo.raster._memory_resource.MemoryLease`

- `__init__(self, handle: ct.c_void_p) -> None`
- `bytes — property`
- `alignment_bytes — property`
- `close(self) -> None`

### `cugeo.raster._memory_resource.MemoryResource`

- `__init__(self, handle: ct.c_void_p) -> None`
- `cuda_async_pool(cls, *, cuda_context: int, device_ordinal: int, capacity_bytes: int, record_capacity: int, residency: str='cuda-device', alignment_bytes: int=256) -> 'MemoryResource'`
- `preallocated(cls, allocation: CudaBipAllocation, *, capacity_bytes: int \| None=None, record_capacity: int, alignment_bytes: int=256) -> 'MemoryResource'`
- `rmm(cls, *, cuda_context: int, device_ordinal: int, capacity_bytes: int, initial_pool_size_bytes: int, record_capacity: int, alignment_bytes: int=256) -> 'MemoryResource'`
- `info(self) -> MemoryResourceInfo`
- `rmm_info(self) -> RmmResourceInfo`
- `close(self) -> None`

### `cugeo.raster._sample_minimum_cuda.SampleMinimumExecution`

- `__init__(self, handle: ct.c_void_p, prepared: SampleMinimumPrepared, sources: tuple[Any, ...], destination: Any, status: Any, stream: Any) -> None`
- `query(self) -> bool`
- `wait(self) -> SampleMinimumReceipt`
- `explain(self) -> dict[str, Any]`
- `close(self) -> None`

### `cugeo.raster._sample_minimum_cuda.SampleMinimumPrepared`

- `__init__(self, handle: ct.c_void_p, spec: SampleMinimumSpec, context: int) -> None`
- `enqueue(self, sources: Sequence[Any], destination: Any, status: Any, *, stream: int \| Any=None) -> 'SampleMinimumExecution'`
- `close(self) -> None`

### `cugeo.raster._sample_minimum_cuda.SampleMinimumSpec`

- `__init__(self, width: int, height: int, transforms: Sequence[Affine], *, resampling: Resampling=Resampling.nearest) -> None`
- `prepare_cuda(self, context: int \| None=None) -> 'SampleMinimumPrepared'`

### `cugeo.raster.cuda.CudaExecution`

- `__init__(self, handle: ct.c_void_p, owners: tuple[Any, ...]) -> None`
- `query(self) -> bool`
- `compute_receipt — property`
- `wait(self) -> tuple[Any, Any, Any]`
- `close(self) -> None`

### `cugeo.raster.cuda.CudaOrthorectify`

- `__init__(self, plan: Orthorectify, *, context: int \| None=None, maximum_pixels: int \| None=None) -> None`
- `scratch_layout(self, tile: Sequence[int]) -> dict[str, int]`
- `result_transfer_bytes(self) -> int`
- `plan_geometry(self, dem: Any, *, tile: Sequence[int], scratch: Any, status: Any, stream: int \| Any=None, terrain_origin: tuple[int, int]=(0, 0), terrain_validity: Any \| None=None) -> CudaOrthorectifyGeometry`
- `sample(self, geometry: CudaOrthorectifyGeometry, source: Any \| None, destination: Any, **kwargs: Any) -> CudaOrthorectifyExecution`
- `close(self) -> None`

### `cugeo.raster.cuda.CudaOrthorectifyExecution`

- `__init__(self, handle: ct.c_void_p, geometry: 'CudaOrthorectifyGeometry', destination: Any, destination_validity: Any \| None, owners: tuple[Any, ...]) -> None`
- `receipt — property`
- `compute_receipt — property`
- `query(self) -> bool`
- `wait(self) -> OrthorectifyResult`
- `result(self) -> dict[str, Any]`
- `close(self) -> None`

### `cugeo.raster.cuda.CudaOrthorectifyGeometry`

- `__init__(self, handle: ct.c_void_p, prepared: 'CudaOrthorectify', tile: tuple[int, int, int, int], status: Any, owners: tuple[Any, ...]) -> None`
- `tile — property`
- `receipt — property`
- `source_window — property`
- `query(self) -> bool`
- `wait(self) -> 'CudaOrthorectifyGeometry'`
- `result(self) -> dict[str, Any]`
- `sample(self, source: Any \| None, destination: Any, *, stream: int \| Any=None, source_origin: tuple[int, int] \| None=None, source_validity: Any \| None=None, destination_validity: Any \| None=None) -> CudaOrthorectifyExecution`
- `close(self) -> None`

### `cugeo.raster.cuda.CudaReproject`

- `__init__(self, plan: Reproject, *, context: int \| None=None, maximum_pixels: int \| None=None) -> None`
- `memory(self) -> dict[str, Any]`
- `enqueue(self, source: Any, destination: Any, status: Any, scratch: Any, *, stream: int \| Any=None, destination_origin: tuple[int, int]=(0, 0), source_validity: Any \| None=None, destination_validity: Any \| None=None, producer_handoff: bool=False) -> CudaReprojectExecution`
- `close(self) -> None`

### `cugeo.raster.cuda.CudaReprojectExecution`

- `__init__(self, handle: ct.c_void_p, owners: tuple[Any, ...]) -> None`
- `query(self) -> bool`
- `compute_receipt — property`
- `wait(self) -> tuple[Any, Any, Any]`
- `close(self) -> None`

### `cugeo.raster.cuda.CudaWarp`

- `__init__(self, plan: AffineWarp, *, context: int \| None=None) -> None`
- `enqueue(self, source: Any, destination: Any, status: Any, *, stream: int \| Any=None, destination_origin: tuple[int, int]=(0, 0), source_validity: Any \| None=None, destination_validity: Any \| None=None, producer_handoff: bool=False) -> CudaExecution`
- `close(self) -> None`

### `cugeo.raster.diagnostics.ReadBatchReceipt`

- `completed_prefix_count — property`

### `cugeo.raster.diagnostics.SensorEvaluation`

- `success — property`

### `cugeo.raster.geolocation.GeolocationGrid`

- `__init__(self, x, y, *, source_shape, crs, offsets=(0.0, 0.0), steps=(1.0, 1.0), convention='corner', separable=False, x_nodata=None)`
- `from_pair(cls, x, y, *, source_shape, crs)`
- `crs — property`
- `source_shape — property`
- `metadata — property`
- `suggested_output(self, destination_crs, *, resolution=None, dst_width=None, dst_height=None, context=None, stream=None, workspace_budget_bytes=0, memory_budget_bytes=None, return_receipt=False, _retained_input_bytes=0, _retained_output_bytes=0)`
- `prepare(self, destination_shape, dtype, destination_transform, *, destination_crs, resampling=None, source_nodata=None, output_fill=0, nodata_policy=0, invalid_output_policy=0, context=None, stream=None, maximum_pixels=None, workspace_budget_bytes=0)`
- `enqueue_file(self, source, destination, status, destination_transform, *, destination_crs, memory_budget_bytes, indexes=None, destination_validity=None, cancellation=None, stream=None, preferred_shape=(256, 256), minimum_shape=(1, 1), resampling=None, source_nodata=None, output_fill=0, nodata_policy=0, invalid_output_policy=0, trace=False)`

### `cugeo.raster.io.BandInfo`

- `scale_metadata — property`
- `offset_metadata — property`

### `cugeo.raster.io.Georeference`

- `rpcs — property`
- `crs — property`

### `cugeo.raster.io.ImageInfo`

- `shape — property`
- `indexes — property`
- `storage_layout — property`

### `cugeo.raster.io.MetadataCatalog`

- `domain(self, bidx: int=0, name: str='') -> MetadataDomain \| None`

### `cugeo.raster.io.MetadataValue`

- `is_present — property`

### `cugeo.raster.io.ReadBatchError`

- `__init__(self, message: str, batch: Any) -> None`

### `cugeo.raster.io.ReadBatchPlan`

- `__init__(self, handle: ct.c_void_p, source: 'RasterSource', requests: tuple[ReadRequest, ...], schemas: tuple[_ReadSchema, ...], layouts: tuple[str, ...], allocation_layouts: tuple[str, ...] \| None, info: ReadBatchPlanInfo, worker_decision: ReadWorkerDecision) -> None`
- `requests — property`
- `layouts — property`
- `layout — property`
- `closed — property`
- `close(self) -> None`

### `cugeo.raster.io.ReadCancellation`

- `__init__(self) -> None`
- `closed — property`
- `cancel(self) -> None`
- `close(self) -> None`

### `cugeo.raster.io.Sentinel2AssetMetadata`

- `crs — property`

### `cugeo.raster.io.Sentinel2Reader`

- `read_many(self, windows: Any, *, out: Any=None, stream: Any=None, context: Any=None, session: Any=None, return_receipt: bool=False) -> Any`
- `closed — property`
- `close(self) -> None`

### `cugeo.raster.io.jpeg2000.Jpeg2000AffineExecution`

- `__init__(self, handle: ct.c_void_p, decode_scratch: Any, sampled_scratch: Any, destination: Any, status: Any, destination_validity: Any, prepared: Jpeg2000AffinePrepared, stream_owner: Any) -> None`
- `closed — property`
- `explain(self) -> dict[str, Any]`
- `query(self) -> bool`
- `wait(self) -> Any`
- `close(self) -> None`

### `cugeo.raster.io.jpeg2000.Jpeg2000AffinePrepared`

- `__init__(self, handle: ct.c_void_p, source: Jpeg2000Source, stream_owner: Any, stream: int, destination_shape: tuple[int, int]) -> None`
- `closed — property`
- `scratch_shape — property`
- `scratch_dtype — property`
- `explain(self) -> dict[str, Any]`
- `enqueue(self, *, decode_scratch: Any \| None, destination: Any, status: Any, destination_validity: Any \| None=None, sampled_scratch: Any \| None=None, stream: Any=None, wait_for_slot: bool=False) -> 'Jpeg2000AffineExecution \| None'`
- `close(self) -> None`

### `cugeo.raster.io.jpeg2000.Jpeg2000Execution`

- `__init__(self, handle: ct.c_void_p, destination: Any, prepared: Jpeg2000Prepared, stream_owner: Any) -> None`
- `explain(self) -> dict[str, Any]`
- `query(self) -> bool`
- `wait(self) -> Any`
- `close(self) -> None`

### `cugeo.raster.io.jpeg2000.Jpeg2000Info`

- `shape — property`

### `cugeo.raster.io.jpeg2000.Jpeg2000Prepared`

- `__init__(self, handle: ct.c_void_p, source: Jpeg2000Source, stream_owner: Any, stream: int) -> None`
- `closed — property`
- `explain(self) -> dict[str, Any]`
- `read_device_into(self, destination: Any, *, discard_levels: int=0, window: _core.Window \| None=None, stream: Any=None, wait_for_slot: bool=False) -> 'Jpeg2000Execution \| None'`
- `close(self) -> None`

### `cugeo.raster.io.jpeg2000.Jpeg2000RejectedError`

- `__init__(self, message: str, receipt: Any) -> None`

### `cugeo.raster.io.jpeg2000.Jpeg2000RejectionReason`

- `label — property`

### `cugeo.raster.io.jpeg2000.Jpeg2000Source`

- `__init__(self, path: os.PathLike[str] \| str) -> None`
- `metadata_catalog — property`
- `block_shape — property`
- `read_device_into_nvimagecodec(self, destination: Any, *, stream: int \| Any=None, window: _core.Window \| None=None, indexes: Any=None) -> _core.NvImageCodecExecution`
- `read_device_into(self, destination: Any, *, context: int \| Any, stream: int \| Any=None, max_compressed_bytes: int, discard_levels: int=0, window: _core.Window \| None=None, backend: str='nvjpeg2k', device_scratch_bytes: int \| None=None, pinned_scratch_bytes: int \| None=None, device_resource: Any=None, pinned_resource: Any=None, pool: Any=None, wait_for_slot: bool=False, indexes: Any=None) -> 'Jpeg2000Execution \| None'`
- `read_many_device_into(self, destination: Any, windows: Any, *, context: int \| Any, stream: int \| Any=None, max_compressed_bytes: int, device_resource: Any=None, pinned_resource: Any=None, pool: Any=None, indexes: Any=None, _submit: bool=False) -> Jpeg2000BatchReceipt \| PendingBatch \| None`
- `submit_many_device_into(self, destination: Any, windows: Any, **options: Any) -> PendingBatch \| None`
- `decoder_lanes — property`
- `closed — property`
- `close(self) -> None`

### `cugeo.raster.io.jpeg2000.PendingBatch`

- `__init__(self, handle: ct.c_void_p, output: Any, source: Any, context: int, stream: Any) -> None`
- `query(self) -> bool`
- `complete(self) -> tuple[Any, Jpeg2000BatchReceipt]`
- `closed — property`
- `close(self) -> None`

### `cugeo.raster.io.nvcomp.DeflateTiffIntegrityError`

- `__init__(self, message: str, receipt: DeflateTiffReceipt) -> None`

### `cugeo.raster.io.nvcomp.DeflateTiffPending`

- `__init__(self, count: int, owners: Any, stream_owner: Any, resources: tuple[MemoryResource, ...]) -> None`
- `closed — property`
- `query(self) -> bool`
- `complete(self) -> DeflateTiffReceipt`
- `close(self) -> None`

### `cugeo.raster.io.nvcomp.DeflateTiffReader`

- `__init__(self, *, stream: Any=None, host_threads: int=1, max_pinned_bytes: int \| None=None, max_device_bytes: int \| None=None, device_resource: MemoryResource \| None=None, pinned_resource: MemoryResource \| None=None) -> None`
- `closed — property`
- `submit_many_into(self, requests: Sequence[DeflateTiffRequest]) -> 'DeflateTiffPending'`
- `close(self) -> None`

### `cugeo.raster.io.nvimagecodec.NvImageCodecExecution`

- `__init__(self, handle: ct.c_void_p, destination: Any, source: Any) -> None`
- `explain(self) -> dict[str, Any]`
- `query(self) -> bool`
- `wait(self) -> Any`
- `close(self) -> None`

### `cugeo.raster.io.nvtiff.DeviceReadDestinationSpec`

- `from_array(cls, destination: Any) -> 'DeviceReadDestinationSpec'`

### `cugeo.raster.io.nvtiff.DeviceReadExecution`

- `__init__(self, handle: ct.c_void_p, prepared: DeviceReadPrepared \| DeviceReadPool, owners: tuple[Any, Any, Any, Any, Any], destinations: tuple[Any, ...], results: tuple[DeviceReadResult, ...], receipt: DeviceReadReceipt \| None, pool_receipt: DeviceReadPoolReceipt \| None) -> None`
- `query(self) -> bool`
- `wait(self) -> tuple[tuple[DeviceReadResult, ...], DeviceReadReceipt]`
- `explain(self) -> dict[str, Any]`
- `chronology(self) -> dict[str, Any]`
- `close(self) -> None`

### `cugeo.raster.io.nvtiff.DeviceReadPlan`

- `__init__(self, handle: ct.c_void_p, specifications: tuple[tuple[Any, ...], ...], *, _defer_info: bool=False) -> None`
- `explain(self) -> dict[str, Any]`
- `prepare(self, *, stream: int \| Any=None, device_resource: MemoryResource, pinned_resource: MemoryResource, admission: MemoryAdmission) -> 'DeviceReadPrepared'`
- `prepare_pool(self, *, members: Sequence[DeviceReadPoolMember], admission: MemoryAdmission, selection_policy: DeviceReadPoolPolicy, retained_capacity_limit_bytes: int) -> 'DeviceReadPool'`
- `close(self) -> None`

### `cugeo.raster.io.nvtiff.DeviceReadPool`

- `__init__(self, handle: ct.c_void_p, plan: DeviceReadPlan, members: tuple[tuple[int, Any, MemoryResource, MemoryResource], ...], admission: MemoryAdmission, prepare_info: DeviceReadPoolInfo \| None) -> None`
- `configure_default(self) -> None`
- `info(self) -> DeviceReadPoolInfo`
- `explain(self) -> dict[str, Any]`
- `enqueue(self, requests: Sequence[DeviceReadRequest]) -> 'DeviceReadExecution'`
- `close(self) -> None`

### `cugeo.raster.io.nvtiff.DeviceReadPrepared`

- `__init__(self, handle: ct.c_void_p, plan: DeviceReadPlan, stream: int, stream_owner: Any, device_resource: MemoryResource, pinned_resource: MemoryResource, admission: MemoryAdmission, receipt: DeviceReadPrepareReceipt \| None) -> None`
- `enqueue(self, requests: Sequence[DeviceReadRequest]) -> 'DeviceReadExecution'`
- `close(self) -> None`

### `cugeo.raster.io.nvtiff.DeviceReadRequest`

- `specification(self) -> DeviceReadRequestSpec`

### `cugeo.raster.io.nvtiff.DeviceReadSubmissionError`

- `__init__(self, message: str, results: tuple[Any, ...]) -> None`

### `cugeo.raster.io.nvtiff.NvTiffExecution`

- `__init__(self, handle: ct.c_void_p, destination: Any, source: Any) -> None`
- `explain(self) -> dict[str, Any]`
- `query(self) -> bool`
- `wait(self) -> Any`
- `close(self) -> None`

### `cugeo.raster.io.nvtiff.NvTiffPrepared`

- `__init__(self, handle: ct.c_void_p, source: RasterSource, stream: int, stream_owner: Any, image_info: dict[str, Any]) -> None`
- `record_cost(self) -> Any`
- `decode_into(self, destination: Any, *, window: Window \| None=None, stream: Any=None) -> 'NvTiffExecution'`
- `close(self) -> None`

### `cugeo.raster.lowlevel.AffineWarp`

- `__init__(self, source_shape: Sequence[int], destination_shape: Sequence[int], dtype: Any, destination_to_source: Affine, *, resampling: Resampling=Resampling.nearest, source_nodata: float \| None=None, output_fill: float=0, nodata_policy: int=0, invalid_output_policy: int=0) -> None`
- `explain(self) -> dict[str, Any]`
- `tiles(self, *, preferred_shape: tuple[int, int]=(1024, 1024), device_budget_bytes: int) -> dict[str, Any]`
- `prepare_cuda(self, context: int \| None=None, *, stream=None) -> 'CudaWarp'`
- `warp(self, source: Any, *, source_validity: Any \| None=None, return_status: bool=False, return_receipt: bool=False) -> Any`
- `warp_into(self, source: Any, destination: Any, *, destination_origin: tuple[int, int]=(0, 0), source_validity: Any \| None=None, return_status: bool=False, return_receipt: bool=False) -> Any`
- `close(self) -> None`

### `cugeo.raster.lowlevel.CompositeHostSession`

- `__init__(self, plan: Composite, tile: _CompositeTileV1, workspace: Any \| None) -> None`
- `accumulate(self, data: Any, *, validity: Any \| None=None, status: Any \| None=None, quality: Any \| None=None, index: Any \| None=None, key: Any \| None=None, qa_class: Any \| None=None, score: Any \| None=None, metric: Any \| None=None, scene_id: int, timestamp: Any=0, source_ordinal: int \| None=None, ordinal: int \| None=None) -> None`
- `next_pass(self) -> None`
- `receipt(self) -> dict[str, Any]`
- `receipt_v2(self) -> dict[str, Any]`
- `finalize(self) -> CompositeResult`
- `finalize_into(self, data: Any, validity: Any, status: Any, count: Any, *, scene_id: Any \| None=None, timestamp: Any \| None=None, scene_ordinal: Any \| None=None, selected_key: Any \| None=None, uncertainty: Any \| None=None) -> CompositeResult`
- `close(self) -> None`

### `cugeo.raster.lowlevel.CorrectedRPCTransformer`

- `__init__(self, rpcs, correction=(0, 1, 0, 0, 0, 1), **rpc_options)`

### `cugeo.raster.lowlevel.OrthorectifyCancellation`

- `__init__(self) -> None`
- `cancel(self) -> None`
- `close(self) -> None`

### `cugeo.raster.lowlevel.OrthorectifyFileError`

- `__init__(self, message: str, receipt: dict[str, Any]) -> None`

### `cugeo.raster.lowlevel.OrthorectifyFileExecution`

- `__init__(self, handle: ct.c_void_p, result: OrthorectifyResult, owners: tuple[Any, ...]) -> None`
- `data — property`
- `validity — property`
- `status — property`
- `receipt — property`
- `query(self) -> bool`
- `wait(self) -> OrthorectifyResult`
- `close(self) -> None`

### `cugeo.raster.lowlevel.OrthorectifyFilePlan`

- `__init__(self, plan: Orthorectify, image: os.PathLike[str] \| str \| RasterSource, dem: os.PathLike[str] \| str \| RasterSource, *, budget_bytes: int, backend_policy: Mapping[str, str], preferred_shape: tuple[int, int]=(1024, 1024), minimum_shape: tuple[int, int]=(64, 64), image_index: int=0, dem_image_index: int=0, buffer_policy: str='library-reusable') -> None`
- `explain(self) -> dict[str, Any]`
- `execute_host(self, destination: Any \| None=None, *, destination_validity: Any \| None=None, status: Any \| None=None, cancellation: OrthorectifyCancellation \| None=None, buffers: OrthorectifyHostBuffers \| None=None) -> OrthorectifyFileExecution`
- `execute_cuda(self, destination: Any, *, stream: int \| Any=None, arena: Mapping[str, Any], context: int \| None=None, maximum_pixels: int \| None=None, destination_validity: Any \| None=None, status: Any \| None=None, cancellation: OrthorectifyCancellation \| None=None) -> OrthorectifyFileExecution`
- `close(self) -> None`

### `cugeo.raster.lowlevel.OrthorectifyGeometry`

- `__init__(self, handle: ct.c_void_p, plan: 'Orthorectify', scratch: Any, terrain_owners: tuple[Any, ...], receipt: dict[str, Any]) -> None`
- `source_window — property`
- `tile — property`
- `sample(self, source: Any \| None, destination: Any \| None=None, *, source_origin: tuple[int, int] \| None=None, source_validity: Any \| None=None, destination_validity: Any \| None=None, status: Any \| None=None) -> OrthorectifyResult`
- `close(self) -> None`

### `cugeo.raster.lowlevel.OrthorectifyHostBuffers`

- `__init__(self) -> None`
- `retained_bytes — property`
- `close(self) -> None`

### `cugeo.raster.lowlevel.PreparedLayoutCopy`

- `__init__(self, source: Any, out: Any, *, policy: str \| PreparedLayoutCopyPolicy=PreparedLayoutCopyPolicy.AUTO, max_workers: int=0, parallel_threshold_bytes: int=4 * 1024 * 1024, memory_budget_bytes: int=64 * 1024 * 1024) -> None`
- `memory_info(source: Any, out: Any, *, policy: str \| PreparedLayoutCopyPolicy=PreparedLayoutCopyPolicy.AUTO, max_workers: int=0, parallel_threshold_bytes: int=4 * 1024 * 1024) -> PreparedLayoutCopyMemory`
- `execute(self, source: Any, out: Any) -> PreparedLayoutCopyResult`
- `close(self) -> None`

### `cugeo.raster.lowlevel.RasterSource`

- `__init__(self, path: os.PathLike[str] \| str, *, cache_bytes: int=0, memory_budget_bytes: int \| None=None, retained_input_bytes: int=0) -> None`
- `info — property`
- `info(self, value)`
- `memory_info — property`
- `reopen(self)`
- `refresh_info(self) -> dict[str, Any]`
- `rpc_model(self) -> RpcModel \| None`
- `plan_read(self, window: Window \| None=None, *, image: int=0) -> dict[str, Any]`
- `plan_reads(self, requests: Sequence[ReadRequest \| Window], *, out: Sequence[Any] \| None=None, out_dtype: Any \| None=None, policy: ReadPolicy \| None=None, memory_budget_bytes: int \| None=None, backend: str \| ReadBackendPolicy \| None=None, allow_sub_batches: bool \| None=None, max_workers: int \| None=None) -> ReadBatchPlan`
- `read_many(self, requests: Sequence[ReadRequest \| Window] \| ReadBatchPlan, *, out: Sequence[Any] \| None=None, out_dtype: Any \| None=None, policy: ReadPolicy \| None=None, memory_budget_bytes: int \| None=None, backend: str \| ReadBackendPolicy \| None=None, allow_sub_batches: bool \| None=None, max_workers: int \| None=None, cancellation: ReadCancellation \| None=None) -> ReadBatch`
- `read_many_into(self, requests: Sequence[ReadRequest \| Window] \| ReadBatchPlan, outputs: Sequence[Any], *, policy: ReadPolicy \| None=None, memory_budget_bytes: int \| None=None, backend: str \| ReadBackendPolicy \| None=None, allow_sub_batches: bool \| None=None, max_workers: int \| None=None, cancellation: ReadCancellation \| None=None) -> ReadBatch`
- `read(self, window: Window \| None=None, *, image: int=0) -> Any`
- `read_into(self, destination: Any, window: Window \| None=None, *, image: int=0) -> Any`
- `read_device_into(self, destination: Any, *, stream: int \| Any=None, extension_path: os.PathLike[str] \| str \| None=None, window: Window \| None=None) -> 'NvImageCodecExecution'`
- `read_device_into_nvtiff(self, destination: Any, *, stream: int \| Any=None, window: Window \| None=None) -> 'NvTiffExecution'`
- `prepare_nvtiff(self, *, stream: int \| Any=None) -> 'NvTiffPrepared'`
- `closed — property`
- `close(self) -> None`

### `cugeo.raster.lowlevel.Reproject`

- `__init__(self, source_shape: Sequence[int], destination_shape: Sequence[int], dtype: Any, source_transform: Affine, destination_transform: Affine, *, source_crs: Any, destination_crs: Any, resampling: Resampling=Resampling.nearest, source_nodata: float \| None=None, output_fill: float=0, nodata_policy: int=0, invalid_output_policy: int=0, _rpc=None, host_memory_budget_bytes=None, retained_input_bytes=0) -> None`
- `memory_info — property`
- `explain(self) -> dict[str, Any]`
- `cuda_scratch_bytes(self, destination_shape: Sequence[int] \| None=None) -> int`
- `prepare_cuda(self, *, context: int \| None=None, maximum_pixels: int \| None=None, stream=None) -> 'CudaReproject'`
- `warp(self, source: Any, *, source_validity: Any \| None=None, return_status: bool=False, return_receipt: bool=False) -> Any`
- `warp_into(self, source: Any, destination: Any, *, destination_origin: tuple[int, int]=(0, 0), source_validity: Any \| None=None, return_status: bool=False, return_receipt: bool=False) -> Any`
- `close(self) -> None`

### `cugeo.raster.lowlevel.RpcModel`

- `__init__(self, geotiff_values: Sequence[float] \| RPC, *, correction=None) -> None`
- `from_geotiff(cls, metadata: Sequence[float] \| RPC, *, correction=None) -> 'RpcModel'`
- `geotiff_values — property`
- `explain(self) -> dict[str, Any]`
- `evaluate(self, longitude: float, latitude: float, height: float) -> SensorEvaluation`
- `ground_to_pixel(self, longitude: float, latitude: float, height: float) -> SensorEvaluation`
- `uncertainty(self, points_ecef, noise=None, known=None, *, frame_anchor, observation_epoch, step_metres, out=None, statuses=None, stream=None, memory_budget_bytes=512 * 1024 * 1024, context=None)`
- `close(self) -> None`

### `cugeo.raster.lowlevel.RpcUncertaintyResult`

- `pixels — property`
- `ground_partials_ecef — property`
- `ground_partials_enu — property`
- `sensor_partials — property`
- `covariance_enu — property`
- `le90 — property`
- `ce90 — property`
- `wait(self)`
- `query(self)`

### `cugeo.raster.lowlevel.Terrain`

- `__init__(self, *, shape: Sequence[int], transform: Affine, crs: Any, dtype: Any, resampling: Resampling=Resampling.bilinear, scale: float=1.0, offset: float=0.0, nodata: float \| None=None, units: str='metre', vertical_reference: str='wgs84_ellipsoid') -> None`
- `raster(cls, *, grid: Mapping[str, Any] \| None=None, **kwargs: Any) -> 'Terrain'`
- `explain(self) -> dict[str, Any]`
- `close(self) -> None`

### `cugeo.raster.lowlevel.Window`

- `from_slices(cls, rows, cols, height=-1, width=-1, boundless=False)`
- `flatten(self)`
- `todict(self)`
- `toranges(self)`
- `toslices(self)`
- `crop(self, height, width)`
- `round_offsets(self, **kwds)`
- `round_lengths(self, **kwds)`

### `cugeo.raster.rpc.RPC`

- `to_dict(self)`
- `to_gdal(self)`
- `from_gdal(cls, rpcs)`

### `cugeo.raster.transform.AffineTransformer`

- `__init__(self, affine_transform)`
- `xy(self, rows, cols, *, offset='center')`
- `rowcol(self, xs, ys, *, op=None)`

### `cugeo.raster.transform.RPCTransformer`

- `__init__(self, rpcs, **rpc_options)`
- `closed — property`
- `close(self)`
- `xy(self, rows, cols, zs=None, offset='center')`
- `rowcol(self, xs, ys, zs=None, op=None)`
- `transform(self, xs, ys, zs, *, direction='forward', out=None, status=None, stream=None, memory_budget_bytes=512 * 1024 * 1024)`
