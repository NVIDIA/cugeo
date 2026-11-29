<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust SIMT benchmark adapter contract

The experimental `experiments/rust-simt` binary exposes a file-based adapter
for benchmark orchestration. It is an integration surface for experimental
CUDA Oxide implementations, not a public cugeo-proj API or a qualified backend.
It contains no reference oracle, dataset generation, comparison, ledger, or
report behavior.

Invoke it as:

```text
cugeo-proj-rust-simt adapter REQUEST.json RESPONSE.json
```

The request schema is `cugeo.proj.rust-simt-adapter-request.v1`. The response
schema is `cugeo.proj.rust-simt-adapter-response.v1`. The adapter rejects every
other schema. A projection request has this shape:

```json
{
  "schema": "cugeo.proj.rust-simt-adapter-request.v1",
  "device_ordinal": 0,
  "row_count": 1000000,
  "operation": {
    "kind": "projection",
    "source_crs": "EPSG:4326",
    "target_crs": "EPSG:32631"
  },
  "schedule": ["first_call", "warmup", "canonical", "canonical"],
  "inputs": {
    "x": {"path": "/tmp/lon.f64", "encoding": "raw-f64-le"},
    "y": {"path": "/tmp/lat.f64", "encoding": "raw-f64-le"}
  },
  "outputs": {
    "x": {"path": "/tmp/easting.f64", "encoding": "raw-f64-le"},
    "y": {"path": "/tmp/northing.f64", "encoding": "raw-f64-le"},
    "status": {"path": "/tmp/status.u8", "encoding": "raw-u8"}
  }
}
```

`operation.kind` selects the operation fields and the required files:

| Kind | Operation fields | Input files | Output files |
| --- | --- | --- | --- |
| `projection` | `source_crs`, `target_crs` | `x`, `y` | `x`, `y`, `status` |
| `geocentric` | `profile`, `direction` | `x`, `y`, `z` | `x`, `y`, `z`, `status` |
| `helmert` | `profile`, `direction`, `epoch_mode`, optional `coordinate_epoch` | `x`, `y`, `z`, `epoch` | `x`, `y`, `z`, `epoch`, `status` |
| `frame` | `direction` | `x`, `y`, `z` | `x`, `y`, `z`, `status` |

The adapter rejects any operation field or file that the selected kind does
not define. It also rejects a missing required field or file.

A `projection` request selects an experimental projection by its registered
CRS pair. The CRS strings must be non-empty and distinct. The CRS order selects
the direction. The adapter uses cugeo-proj operation selection and lowering, then
converts the canonical wire into typed Rust SIMT parameters. Unsupported,
ambiguous, or composed requests fail before CUDA launch.

The projection kind covers fixed-zone WGS 84 Universal Transverse Mercator
(UTM) and the registered cylindrical, general Transverse Mercator, conformal,
azimuthal, equal-area, Sinusoidal, Robinson, Equal Earth, Mollweide, Eckert IV,
Eckert VI, and Natural Earth profiles. It also covers both registered Hotine
Oblique Mercator variants, Krovak orientations, Geostationary Satellite View
sweep axes, Oblique Stereographic, and Winkel Tripel. Forward projection inputs
are longitude and latitude in degrees. Inverse projection inputs are projected
coordinates in the target CRS units.

The `geocentric`, `helmert`, and `frame` kinds select experimental
three-dimensional coordinate operations. Geocentric and Helmert requests use
the exact profile IDs from the canonical registry. Frame has one registered
profile and therefore needs no profile field. `direction` is `forward` or
`inverse`. Dynamic Helmert profiles accept `fixed` or `per-row` epoch mode.
Fixed mode also needs `coordinate_epoch` in the inclusive range 1900 through
2200. Static profiles require `static` mode. Every Helmert request supplies
epoch input and output files. Static and fixed Helmert modes ignore the per-row
epoch input. This uniform file shape keeps each action at one kernel launch.

```json
{
  "schema": "cugeo.proj.rust-simt-adapter-request.v1",
  "device_ordinal": 0,
  "row_count": 1000000,
  "operation": {
    "kind": "helmert",
    "profile": "epsg-7790-itrf2008-to-itrf2014",
    "direction": "forward",
    "epoch_mode": "per-row"
  },
  "schedule": ["first_call", "warmup", "canonical", "canonical"],
  "inputs": {
    "x": {"path": "/tmp/lon.f64", "encoding": "raw-f64-le"},
    "y": {"path": "/tmp/lat.f64", "encoding": "raw-f64-le"},
    "z": {"path": "/tmp/height.f64", "encoding": "raw-f64-le"},
    "epoch": {"path": "/tmp/epoch.f64", "encoding": "raw-f64-le"}
  },
  "outputs": {
    "x": {"path": "/tmp/out-lon.f64", "encoding": "raw-f64-le"},
    "y": {"path": "/tmp/out-lat.f64", "encoding": "raw-f64-le"},
    "z": {"path": "/tmp/out-height.f64", "encoding": "raw-f64-le"},
    "epoch": {"path": "/tmp/out-epoch.f64", "encoding": "raw-f64-le"},
    "status": {"path": "/tmp/status.u8", "encoding": "raw-u8"}
  }
}
```

Each input file contains exactly `row_count` contiguous IEEE-754 binary64
values in little-endian byte order. All input and output paths must be
distinct. Paths are interpreted from the adapter process's working directory.
Benchmark orchestrators should use absolute paths.

The schedule is fixed. The adapter prepares one CUDA context, stream,
module, input allocation, and output allocation, then performs the four named
actions in order. Each action is exactly one Rust SIMT kernel launch. This
preserves the prepared resources across the first call, warmup, and two
canonical samples. `first_call` means the first transform launch in this
adapter invocation after preparation; it is not a process-cold or driver-cache
cold claim.

Each action is bracketed by CUDA events. Event synchronization happens after
each launch. The response records nanoseconds derived by rounding cuda-oxide's
f32 millisecond event result. The adapter owns these timings because an
external process timer cannot isolate a kernel while retaining one prepared
session. Context and module preparation, allocation, transfers, output
materialization, and file I/O are outside every interval.

A successful response has this shape:

```json
{
  "schema": "cugeo.proj.rust-simt-adapter-response.v1",
  "status": "ok",
  "backend": {
    "name": "cuda-oxide",
    "implementation": "rust-simt-poder-engsager6-v2",
    "crate_version": "0.1.0",
    "proj_version": "9.9.0",
    "cuda_oxide_revision": "6abfaa091e29a6275c1943895bfbc97efa306e98"
  },
  "device_ordinal": 0,
  "operation": {
    "kind": "projection",
    "source_crs": "EPSG:4326",
    "target_crs": "EPSG:32631"
  },
  "row_count": 1000000,
  "timing": {
    "owner": "cugeo-proj-rust-simt-adapter",
    "clock": "cuda-event",
    "source_unit": "f32-milliseconds",
    "boundary": "each action is one device-resident Rust SIMT kernel launch; context/module setup, allocation, host-device transfer, output materialization, and file I/O excluded",
    "actions": [
      {"ordinal": 0, "phase": "first_call", "sample_index": null, "duration_ns": 410000},
      {"ordinal": 1, "phase": "warmup", "sample_index": null, "duration_ns": 390000},
      {"ordinal": 2, "phase": "canonical", "sample_index": 0, "duration_ns": 380000},
      {"ordinal": 3, "phase": "canonical", "sample_index": 1, "duration_ns": 379000}
    ]
  },
  "outputs": {
    "x": {"path": "/tmp/easting.f64", "encoding": "raw-f64-le", "byte_count": 8000000},
    "y": {"path": "/tmp/northing.f64", "encoding": "raw-f64-le", "byte_count": 8000000},
    "status": {"path": "/tmp/status.u8", "encoding": "raw-u8", "byte_count": 1000000}
  }
}
```

The response echoes the request operation and lists every output file with its
byte count. `backend.implementation` identifies the Rust SIMT kernel that ran.
The output coordinate files use the same raw binary64 encoding as the inputs. The
status file contains one byte per row using `cugeo_proj_row_status` values from
[`../include/cugeo/proj/proj.h`](../include/cugeo/proj/proj.h). Outputs describe the final
canonical action; all four actions use identical inputs and operation setup.
The adapter validates the complete request and every input length before it
creates a CUDA context. A request or execution failure exits nonzero and does
not emit a successful response.

Calling the binary without arguments runs the exhaustive correctness and
performance experiment.
