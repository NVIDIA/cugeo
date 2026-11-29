<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
<!-- Generated from cugeo-proj/cugeo/proj/__init__.py and source declarations. -->

## Generated export index

The index follows the literal public exports in the Python source. Function signatures
preserve parameter names, defaults, and annotations. The binding column identifies
re-exports and imported definitions. Runtime route conditions belong with each operation.

### `cugeo.proj`

| Export | Declaration | Binding |
| --- | --- | --- |
| `AxisInfo` | Class | `cugeo.proj.crs.AxisInfo` |
| `CRS` | Class | `cugeo.proj.crs.CRS` |
| `CudaExecution` | Class | `cugeo.proj.execution.CudaExecution` |
| `CudaError` | Class | `cugeo.proj.errors.CudaError` |
| `CudaUnavailableError` | Class | `cugeo.proj.errors.CudaUnavailableError` |
| `CugeoProjError` | Class | `cugeo.proj.errors.CugeoProjError` |
| `BufferError` | Class | `cugeo.proj.errors.BufferError` |
| `CaptureError` | Class | `cugeo.proj.errors.CaptureError` |
| `DeviceResource` | Class | `cugeo.proj.device_resource.DeviceResource` |
| `FrameCudaExecution` | Class | `cugeo.proj.execution.FrameCudaExecution` |
| `FrameTransformer` | Class | `cugeo.proj.frame.FrameTransformer` |
| `GeocentricCudaExecution` | Class | `cugeo.proj.execution.GeocentricCudaExecution` |
| `GeocentricTransformer` | Class | `cugeo.proj.geocentric.GeocentricTransformer` |
| `HelmertCudaExecution` | Class | `cugeo.proj.execution.HelmertCudaExecution` |
| `HelmertTransformer` | Class | `cugeo.proj.helmert.HelmertTransformer` |
| `InternalError` | Class | `cugeo.proj.errors.InternalError` |
| `InvalidArgumentError` | Class | `cugeo.proj.errors.InvalidArgumentError` |
| `InvalidCrsError` | Class | `cugeo.proj.errors.InvalidCrsError` |
| `MissingResourceError` | Class | `cugeo.proj.errors.MissingResourceError` |
| `OutOfMemoryError` | Class | `cugeo.proj.errors.OutOfMemoryError` |
| `ProjError` | Class | `cugeo.proj.errors.ProjError` |
| `ProjVersionRequiredError` | Class | `cugeo.proj.errors.ProjVersionRequiredError` |
| `ResourceLimitError` | Class | `cugeo.proj.errors.ResourceLimitError` |
| `Resolution` | Class | `cugeo.proj.resolution.Resolution` |
| `RowFailure` | Class | `cugeo.proj._ffi.structures.RowFailure` |
| `RowStatus` | Class | `cugeo.proj._ffi.structures.RowStatus` |
| `Transformer` | Class | `cugeo.proj.transformer.Transformer` |
| `UnsupportedError` | Class | `cugeo.proj.errors.UnsupportedError` |
| `WorkspaceBusyError` | Class | `cugeo.proj.errors.WorkspaceBusyError` |
| `__version__` | Attribute | `cugeo.proj._core.__version__` |
| `built_with_cuda` | `built_with_cuda() -> bool` | `cugeo.proj._ffi.library.built_with_cuda` |
| `capabilities` | `capabilities() -> dict[str, Any]` | `cugeo.proj._ffi.library.capabilities` |
| `native_library_path` | `native_library_path() -> pathlib.Path` | `cugeo.proj._ffi.library.native_library_path` |

## Generated direct class declarations

These entries list public methods declared on the class. Source signatures may show a receiver parameter. Inherited methods and generated constructors follow the class or external binding named in the export index.

### `cugeo.proj.CRS`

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

### `cugeo.proj.CudaExecution`

- `__init__(self, handle: ct.c_void_p, owners: Iterable[Any], result: tuple[Any, ...], transformer: Any, *, failures: Any \| None, route: bool=False) -> None`
- `failures(self) -> Any`

### `cugeo.proj.DeviceResource`

- `__init__(self, allocate: Callable[[int, int, int], int], deallocate: Callable[[int, int, int, int], Any], *, stream: Any, context: int \| None=None)`
- `close(self) -> None`

### `cugeo.proj.FrameCudaExecution`

- `__init__(self, handle: ct.c_void_p, owners: Iterable[Any], result: tuple[Any, ...], transformer: Any) -> None`

### `cugeo.proj.FrameTransformer`

- `__init__(self, source: str \| int, target: str \| int, *, device_resource: DeviceResource \| None=None)`
- `from_crs(cls, source: str \| int, target: str \| int, *, device_resource: DeviceResource \| None=None) -> 'FrameTransformer'`
- `explain(self) -> dict[str, Any]`
- `transform_device(self, x: Any, y: Any, z: Any, *, validity: Any \| None=None, stream: Any \| None=None) -> FrameCudaExecution`
- `transform_arrow_device(self, *_args: Any, **_kwargs: Any) -> Any`
- `close(self) -> None`

### `cugeo.proj.GeocentricCudaExecution`

- `__init__(self, handle: ct.c_void_p, owners: Iterable[Any], result: tuple[Any, ...], transformer: Any) -> None`

### `cugeo.proj.GeocentricTransformer`

- `__init__(self, source: str \| int, target: str \| int, *, device_resource: DeviceResource \| None=None)`
- `from_crs(cls, source: str \| int, target: str \| int, *, device_resource: DeviceResource \| None=None) -> 'GeocentricTransformer'`
- `explain(self) -> dict[str, Any]`
- `prepared_explain(self) -> dict[str, Any]`
- `transform(self, x: Any, y: Any, z: Any \| None=None, *, validity: Any \| None=None, return_status: bool=False, stream: Any \| None=None) -> tuple[Any, ...]`
- `transform_device(self, x: Any, y: Any, z: Any \| None=None, *, validity: Any \| None=None, stream: Any \| None=None) -> GeocentricCudaExecution`
- `transform_arrow_device(self, *_args: Any, **_kwargs: Any) -> Any`
- `close(self) -> None`

### `cugeo.proj.HelmertCudaExecution`

- `__init__(self, handle: ct.c_void_p, owners: Iterable[Any], result: tuple[Any, ...], prepared: ct.c_void_p, workspace: ct.c_void_p) -> None`

### `cugeo.proj.HelmertTransformer`

- `__init__(self, profile: str, *, direction: str='forward', coordinate_epoch: float \| None=None, per_row_epoch: bool=False)`
- `from_profile(cls, profile: str, **kwargs: Any) -> 'HelmertTransformer'`
- `from_crs(cls, source: str \| int, target: str \| int, **kwargs: Any) -> 'HelmertTransformer'`
- `explain(self) -> dict[str, Any]`
- `transform_device(self, longitude: Any, latitude: Any, height: Any, *, epoch: Any \| None=None, validity: Any \| None=None, stream: Any \| None=None, fixed_q62: bool=False) -> HelmertCudaExecution`
- `transform_arrow_device(self, *_args: Any, **_kwargs: Any) -> Any`

### `cugeo.proj.Resolution`

- `__init__(self, handle: ct.c_void_p)`
- `resolve(cls, source: str \| int \| CRS, target: str \| int \| CRS, *, area_of_interest: tuple[float, float, float, float] \| None=None, resource_directory: str \| os.PathLike[str] \| None=None, operation: str \| dict[str, Any] \| None=None, epoch: float \| None=None, reference_epoch: bool=False) -> 'Resolution'`
- `from_record(cls, record: str \| dict[str, Any], *, resource_directory: str \| os.PathLike[str] \| None=None) -> 'Resolution'`
- `explain(self) -> dict[str, Any]`
- `record(self) -> dict[str, Any]`
- `close(self) -> None`

### `cugeo.proj.Transformer`

- `__init__(self, source: str \| int \| CRS, target: str \| int \| CRS, *, always_xy: bool=True, area_of_interest: tuple[float, float, float, float] \| None=None, resource_directory: str \| os.PathLike[str] \| None=None, operation: str \| dict[str, Any] \| None=None, epoch: float \| None=None, reference_epoch: bool=False, device_resource: DeviceResource \| None=None)`
- `from_crs(cls, source: str \| int \| CRS, target: str \| int \| CRS, *, always_xy: bool=True, area_of_interest: tuple[float, float, float, float] \| None=None, resource_directory: str \| os.PathLike[str] \| None=None, operation: str \| dict[str, Any] \| None=None, epoch: float \| None=None, reference_epoch: bool=False, device_resource: DeviceResource \| None=None) -> 'Transformer'`
- `from_resolution(cls, resolution: Resolution, *, always_xy: bool=True, device_resource: DeviceResource \| None=None) -> 'Transformer'`
- `from_record(cls, record: str \| dict[str, Any], *, resource_directory: str \| os.PathLike[str] \| None=None, always_xy: bool \| None=None, device_resource: DeviceResource \| None=None) -> 'Transformer'`
- `dimensions — property`
- `explain(self) -> dict[str, Any]`
- `prepared_explain(self) -> dict[str, Any]`
- `to_record(self) -> dict[str, Any]`
- `transform(self, x: Any, y: Any, z: Any \| None=None, *, validity: Any \| None=None, return_status: bool=False, return_failures: bool=False, stream: Any \| None=None) -> tuple[Any, ...]`
- `transform_device(self, x: Any, y: Any, z: Any \| None=None, *, validity: Any \| None=None, return_status: bool=False, return_failures: bool=False, stream: Any \| None=None) -> tuple[Any, ...]`
- `enqueue_device(self, x: Any, y: Any, z: Any \| None=None, *, validity: Any \| None=None, stream: Any \| None=None, return_failures: bool=False) -> CudaExecution`
- `close(self) -> None`
