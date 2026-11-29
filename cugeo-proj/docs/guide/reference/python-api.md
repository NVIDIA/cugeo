---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python API

## Array dispatch

`Transformer` selects execution from the input arrays and the method called. A CUDA-capable build does not move a NumPy `transform()` call to the GPU.

| Call and input | Execution | Result |
| --- | --- | --- |
| `transform()` with NumPy arrays | Host | NumPy arrays |
| `transform()` with CuPy arrays | CUDA | CuPy arrays |
| `transform_device()` with host arrays | Stages inputs to CUDA and waits | CuPy arrays |
| `enqueue_device()` | CUDA submission that may copy inputs, pack validity, and allocate outputs or workspace | A `CudaExecution` handle |

Mixing array types in a `transform()` call raises `TypeError`. On a CUDA-capable installation, the following checks make the return types visible.

```{testcode} proj-python-api
import numpy as np
import cupy as cp
from cugeo.proj import Transformer

t = Transformer.from_crs(4326, 32631)
a = np.array([3.0], dtype=np.float64)
x, y = t.transform(a, a)
print(isinstance(x, np.ndarray), isinstance(y, np.ndarray))
x, y = t.transform_device(a, a)
print(isinstance(x, cp.ndarray), isinstance(y, cp.ndarray))
```

```{testoutput} proj-python-api
:hide:
:options: +ELLIPSIS
True True
True True
```

Both pairs of checks should be true. See the {repo}`transformer declarations <cugeo/proj/transformer.py>` for the calls and their options.

## Where are my coordinates and row diagnostics?

A two-dimensional pair takes `x` and `y`. A three-dimensional pair also requires `z`. Synchronous calls return coordinates first, followed by status and then failure information when those diagnostics are selected. Host masks intersect explicit validity.

For `enqueue_device()`, request row causes with `return_failures=True`. Coordinate outputs are separate from `CudaExecution.failures`. Use the execution's completion methods to obtain results. To decide whether a returned row is usable, see [Errors and per-point statuses](errors-and-per-point-statuses.html).

## CRS inputs and metadata

| Input or requested output | Lookup |
| --- | --- |
| EPSG authority | Use the EPSG constructors. `to_epsg()` and `to_authority()` default to confidence 70. |
| WKT | Construct from WKT or use `to_wkt()`. The output default is `WKT1_GDAL`. `WKT2_2015` and `WKT2_2019` are available, with semantic-loss checks. |
| PROJ text or parameters | Construct from PROJ input or export legacy PROJ text. Legacy exports can lose axis or other metadata. |
| Mapping or PROJJSON | Construct from a mapping or PROJJSON. Legacy mapping exports can lose axis or other metadata. |
| Foreign CRS object | `from_user_input()` can obtain WKT through one `to_wkt()` call. |
| Caller-owned WKT buffer | `to_wkt_into()` requires a writable C-contiguous buffer. Its byte count includes the terminating NUL. A short buffer raises `BufferError` before any write. |

CRS metadata exposes native axes, units, and component CRSs. Equality preserves declared axis order. CRS values are immutable and unhashable. Serialize method access when sharing a value. The CRS constructor refuses epoch-bearing WKT metadata, although operation resolution can handle epoch-qualified definitions. See the {repo}`CRS declarations <cugeo/proj/crs.py>` for conversions and metadata access.

## Typed transformers and execution lifetime

`FrameTransformer` handles typed three-ordinate frame composition. `GeocentricTransformer` supports host and device transformations. Height requirements depend on the profile, and promoted 2D profiles can supply zero height. `HelmertTransformer` selects a registered profile or CRS pair. Its parameter convention and static or dynamic coordinate-epoch admission depend on that profile. Typed Python Arrow Device entry points reject N-D layout. See the {repo}`frame <cugeo/proj/frame.py>`, {repo}`geocentric <cugeo/proj/geocentric.py>`, and {repo}`Helmert <cugeo/proj/helmert.py>` declarations.

`CudaExecution`, `FrameCudaExecution`, `GeocentricCudaExecution`, and `HelmertCudaExecution` provide `query`, `wait`, and `close`. They retain data owners until native release succeeds. Borrowed handle calls can be concurrent. `close` is exclusive. If native release fails, retry the close. Retained references are dropped after release. See the {repo}`execution declarations <cugeo/proj/execution.py>`.

### Device resources

`DeviceResource` accepts allocation and deallocation callbacks and an explicit nondefault stream. It uses the current CUDA context by default. Allocated pointers must meet the required alignment, and the stream must be usable. A transformer, workspace, or shared grid retains the resource, and preparation waits on its stream. Deallocation must succeed without raising. An allocation callback's `MemoryError` maps to `OutOfMemoryError`. Other allocation exceptions map to `CudaError`. See the {repo}`DeviceResource declarations <cugeo/proj/device_resource.py>`.

The generated signature index following this introduction covers the 33 public exports, including aliases, methods, defaults, and return types. The export list is defined in {repo}`cugeo.proj.__all__ <cugeo/proj/__init__.py>`.

```{include} _generated/python-exports.md
```
