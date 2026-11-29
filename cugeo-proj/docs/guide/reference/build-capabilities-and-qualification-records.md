---
myst:
  all_links_external: true
---
<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Build capabilities and qualification records

Use these lookups to distinguish the library loaded by an integration, the code it contains, the operations its registry describes and the evidence available for a particular device.

## Which library loaded?

```{testcode} proj-capabilities
from cugeo.proj import built_with_cuda, capabilities, native_library_path

path = native_library_path()
print(path)
print(built_with_cuda())
print(capabilities())
```

```{testoutput} proj-capabilities
:hide:
:options: +ELLIPSIS
...libcugeo_proj.so
False
{'schema_version': 4, ...}
```

`native_library_path()` returns a `pathlib.Path` for the selected native library. The loader requires ABI 12. Selection first honors an explicit override, then a configured Geometry image provider, then installed or checkout payloads. Automatic selection can use an intact installed host payload when the CUDA runtime is unavailable. An explicit override or image selection has no fallback. See the {repo}`loader implementation <cugeo/proj/_ffi/library.py>`.

| Lookup | What it establishes |
| --- | --- |
| `native_library_path()` | The selected library path. |
| `built_with_cuda()` | Whether that library was compiled with the CUDA backend. |
| `capabilities()` | The loaded library's operation registry capabilities. |
| Runtime checks and an executed workload | Whether the driver, context and device are usable in the running environment. |

A compiled backend or registry entry alone does not establish a usable device or a numerical qualification.

## What was compiled?

The checked {repo}`CUDA build contract <config/cuda-build-contract.json>` is the source for the complete 17-source and 34-common-input inventory, compiler settings and artifact groups. The version 3 {repo}`argument-layout registry <registry/cuda_argument_layouts.json>` is the source for the complete kernel argument layouts. The {repo}`CUDA artifact manifests <artifacts/cuda>` identify the source artifacts for implementation groups.

| Build setting | Contract |
| --- | --- |
| Compiler | `nvcc`. `CUDACXX` can override its selection. The contract also names `CUDA_HOME`, `CUDA_PATH`, the executable on `PATH` and `/usr/local/cuda/bin/nvcc`. |
| Compilation | C++17, `-O3`, position-independent host code and precise division and square root, with fp64 storage and calculation and fast math disabled. |
| Default targets | SASS for `sm_75`, `sm_89`, `sm_90` and `sm_100`, and PTX for the first configured architecture, `compute_75` by default. `CUGEO_PROJ_CUDA_ARCHS` overrides the configured architectures. Defaults unsupported by the detected toolkit are omitted. |
| Minimum toolkit for default SASS targets | `sm_75` requires 10.0, `sm_89` and `sm_90` require 11.8, and `sm_100` requires 12.8. |
| Artifact groups | Projection, Helmert, geocentric, frame and Arrow device groups, named in the build contract. |

The {repo}`Rust package manifest <Cargo.toml>` sets a Rust 1.85.1 floor and builds `rlib` and `cdylib` outputs. Default features are empty. `cuda` is optional, `qualification-telemetry` depends on `cuda`, and `experimental-plan-export` is separate. `qualify`, `bench` and `contract-fields` are tool binaries.

Compiled architecture targets describe a build. They do not establish qualification on a particular GPU.

## Which operation and direction are covered?

The canonical {repo}`version 4 operation registry <registry/operations.json>` is the complete profile index. Look up the profile ID, direction, aliases and supported or unsupported scope together. The registry contains 66 projection profiles across 24 families: 62 supported profiles and four unsupported scopes. It also contains nine typed profiles: four Helmert, four geocentric and one frame composition. UTM convergence is a separate top-level feature.

A family name alone does not establish coverage for a CRS pair. Match the selected operation and its parameters to the profile and direction. See [Supported coordinate operations](supported-coordinate-operations.html) for the operation lookup and [Coordinate systems and operation selection](coordinate-systems-and-operation-selection.html) for selection rules.

## Where is the measurement for this device?

The registry separates geographic authority metadata, implementation limits, numerical targets and qualification evidence. Use its profile and implementation entries together with the linked source manifests and records.

| Lookup for `epsg-6933-ellipsoidal-cea` | Checked entry |
| --- | --- |
| Authority area | Consult the registry's authority metadata. It is not an exact plan-admission domain. |
| Implementation acceptance bound | Consult the profile's setup validity and implementation predicate: exact selected operation and variant, PROJ runtime at least 9.8.0, and fp64 storage and calculation. |
| Numerical target | The horizontal target is `1e-06` metres. The implementation is marked `implemented-unqualified`. A target is not a measured error. |
| Source artifact manifest | {repo}`equal_area_manifest.json <artifacts/cuda/equal_area_manifest.json>`, identifying the implementation's source artifact. |
| Qualification lane | None linked. |
| Numerical record | None linked. The registry therefore supplies no numerical qualification for this profile. |

This profile covers EPSG:4326 and EPSG:6933 in forward and inverse directions with `always_xy` axis order. For an entry with records, match the source and data identities, device and runtime identity, direction, units, numerical budget and qualification lane to the workload before using the record as evidence. The {repo}`minimal qualification record <evidence/fixtures/qualification-record-minimal.json>` is fixture data for the schema. It is not a published device qualification.

The {repo}`offline QA matrix <tools/cugeo_proj_dev/qa/qa_matrix.py>` produces a machine-readable report with `--json`. Its stages are cumulative.

| Stage | Checks |
| --- | --- |
| `inventory` | Registry inventory. |
| `contracts` | Registry contracts. |
| `implementation` | Implementation and artifact manifests. Explicitly planned gaps are allowed. This is the default final stage. |
| `qualification` | Linked numerical records and their source, data, runtime, direction, units, budget and lane constraints. |

Select the last stage with `--through`. For example, run the module from the `cugeo-proj` source root.

```{code-block} bash
:class: docs-illustrative-offline-qa-command-run-from-a-checkout

python -m tools.cugeo_proj_dev.qa.qa_matrix --through qualification --json
```

The report contains overall status, the requested final stage and per-stage status, notes and errors. This offline check does not run a GPU. A measurement for a device must come from the underlying run. Use the linked record and its runtime identity to determine whether it applies.
