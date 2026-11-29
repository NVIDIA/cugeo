<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Architecture

cugeo-proj interprets coordinate reference systems and transforms coordinates.
CRS interpretation and operation planning happen on the host. Execution can
use PROJ on the CPU or compiled CUDA kernels on the GPU.

Raster processing and terrain work belong in
{repo}`cugeo-raster <../cugeo-raster/README.md>`, another library of this
repository.
The optional OpenUSD adapter is also a separate build so the core library does
not take an OpenUSD dependency.

The {repo}`CRS interpretation contract <docs/crs-contract.md>` defines the
immutable Python `CRS` and its Rust/C inspection, export and equivalence
service. Native CRS values retain their definitions and network-disabled PROJ
contexts. Projection preparation shares one context across its parsed source,
target, semantic comparisons and operation selection. The retained host
operations then belong to one serialized worker; parallel workers clone the
context and operations together. Interpretation requires no operation admission,
registry match,
coordinate grids or CUDA initialization. Consumers use the public interfaces
and transport full WKT2 or owned handles, preserving declared axes, datums
and compound/bound components.

## The main path

```text
CRS request
    |
    v
PROJ operation selection
    |
    v
registry match -----> explain record
    |
    +----> host execution through PROJ
    |
    +----> CUDA preparation -> workspace -> enqueue -> completion
```

PROJ answers the geodetic question: which operation connects these coordinate
reference systems? The registry answers the product question: does cugeo-proj
implement that exact operation and direction with the required semantics?

The plan is rejected when those answers do not match. cugeo-proj does not remove
an unsupported stage, choose a nearby profile, or add a fallback.

A pair of three-dimensional CRSs takes a second path: `src/resolution/`
resolves the request to one PROJ operation. CUDA preparation lowers it to a route
of typed steps; each projection step still requires a registered executable
profile ([operations](operations.md)). Host preparation uses PROJ stages and can
run a three-dimensional operation as one PROJ stage when no typed route is
available.

## Plans

A plan is immutable. It records the source and target coordinate reference
systems, direction, selected PROJ operation, units, axes, implementation limits, and
registry identity. `explain()` returns this information as structured data.

Host execution uses the exact PROJ operation held by the plan. A large host
transform splits its rows across threads, each with its own clone of the plan's
PROJ executor; [concurrency](concurrency.md) gives the rules. Python
NumPy input always selects this host executor. Optional CuPy installation does
not alter the numerical backend.

## CUDA execution

CUDA adds three objects after the plan:

1. A **prepared transform** binds the plan to the current CUDA context and the
   compiled kernel artifact.
2. A **workspace** owns reusable scratch space and completion storage. It is
   sized before enqueue.
3. An **execution** owns one submitted use of that workspace until the caller
   releases it.

Preparation may load code and allocate device memory, from the caller's device
resource when preparation receives one and with `cudaMalloc` otherwise.
Enqueue does neither. The hot path uses caller-owned device buffers, runs on the caller's stream, and
records completion on that stream. It does not copy coordinates, access files,
access the network, or synchronize the host.

One workspace cannot serve two outstanding executions. Separate transformers
have separate workspaces and can overlap.

## Data and row failures

The native interface describes buffers with an allocation extent, offset,
positive stride, and row count. This supports contiguous arrays, slices,
structure-of-arrays data, interleaved fields, and exact in-place transforms.
Partial overlap and unsafe layouts are rejected before launch.

Every row has an independent status. Null, invalid, out-of-domain, and
numerically failed rows produce quiet NaN coordinates. A validity bitmap keeps
null semantics separate from operation status. An optional cause buffer gives
each row one `cugeo_proj_row_failure` value from the vocabulary in `proj.h`,
which two- and three-dimensional descriptors share. Omitting it leaves every
other output unchanged.

A call-level failure carries one error code, which the layer that owns the
decision chooses from a typed cause: `INVALID_CRS` for a definition the
runtime PROJ refuses, `UNSUPPORTED` for a valid request cugeo-proj does not
execute (an unimplemented computation, a definition the entry point cannot
take, or a resolution record or recorded grid the current PROJ database and
resources do not reproduce), `MISSING_RESOURCE` for an absent grid,
`PROJ_VERSION_REQUIRED` for a runtime PROJ older than a profile requires, and
`PROJ_ERROR` for an unexpected reference fault, including an unavailable PROJ
database. Callers decide on the code, never on the message.

The Python adapters accept real-valued numeric arrays and convert them to FP64.
Native execution buffers, outputs, and calculations remain FP64. Registered
operations carry a maximum one-micrometre error contract for expected-success
rows, except fixed WGS84 UTM forward rows beyond `1e8` metres of northing (see
[coordinate acceptance](operations.md#coordinate-acceptance-and-numerical-agreement)).
Qualification belongs to an exact source, compiled artifact, and runtime
lane; it is not inferred from a successful build.

## Operation ownership

`registry/operations.json` is the canonical operation catalog. It owns the
exact profiles, directions, parameters, domains, units, statuses, backends,
and qualification states.

`registry/cuda_argument_layouts.json` is the canonical parameter layout shared
by Rust and CUDA. The generator writes named Rust and CUDA definitions from
it. This keeps the binary layout stable without scattering numeric parameter
slots through the code.

The projection implementation is grouped by mathematical family. Typed
coordinate operations such as Helmert, geocentric, and frame transforms have
separate interfaces because they use different dimensions and semantics.

`src/local_frame.rs` owns the detached WGS84 ENU frame. Its bounded host
preparation supplies an ECEF origin and ordered basis without PROJ or CUDA
initialization. It consumes the WGS84 ellipsoid constants in `src/geocentric.rs`,
shared with the native geocentric descriptor. The optional USD facade delegates
preparation to this core; its row-vector matrix and device staging consume the
same representation.
See [WGS84 local coordinates](cpp-api.md#wgs84-local-coordinates)
for units, admission and mapping directions.

## Repository map

| Path | Responsibility |
| --- | --- |
| `src/plan.rs`, `src/proj.rs` | Operation selection and immutable plans |
| `src/geocentric.rs` | WGS84 ellipsoid constants shared by geocentric and local-frame preparation |
| `src/local_frame.rs` | Detached WGS84 ENU preparation and local/ECEF host arithmetic |
| `src/proj/crs.rs` | Native CRS interpretation, inspection, identification, export and equivalence |
| `src/resolution/` | Resolution of a request to one PROJ operation, and three-dimensional routes |
| `src/grid/` | Geodetic correction grids: GeoTIFF decoding, verification, and device upload |
| `src/host_threads.rs` | Worker threads for large host transforms |
| `src/registry/` | Typed registry loading, queries, and validation |
| `src/lowering/` | Turns a matched profile into family-specific parameters |
| `src/cuda_arguments/` | Packs named parameters into the CUDA wire layout |
| `src/cuda/` | Context checks, runtime loading, launch, and completion |
| `src/ffi/` | Public C interface, split by operation type |
| `kernels/cuda/` | Ahead-of-time CUDA kernels |
| `cugeo/proj/` | Python objects, native bindings, and execution lifetimes |
| `include/` | Public C headers and header-only C++20 wrappers |
| `tools/cugeo_proj_dev/` | Generators, checks, qualification, and evidence tools |
| `integrations/usd/` | Separately built OpenUSD adapter |

## Python and C boundaries

Python keeps foreign-function definitions in `cugeo/proj/_ffi/`. Transformer
objects own plans and prepared state. Shared execution code retains array and
stream owners until CUDA finishes.

The C interface exposes the same lifecycle directly. Projection, Arrow Device,
Helmert, geocentric, and frame APIs use separate headers. Public structure
sizes and version fields let the library reject incompatible callers.

The C++20 wrapper owns no transformation engine. It is an inline ownership and
descriptor layer over the C interface. The installed `cugeo::proj_cpp` target
links the same shared library. The experimental device-callable UTM target is
separate from that stable host surface.

## OpenUSD adapter

`cugeo-proj-usd` consumes device-resident transform results and writes point,
mesh, curve, instancer, or ellipsoid-patch assets. Device staging, geometry
packing, USD authoring, metadata, and atomic publication are separate internal
components. The adapter calls cugeo-proj for coordinate work rather than carrying
another projection implementation. Its internal execution ownership uses the
shared C++ wrapper. Its public caller-owned C-handle signatures remain
unchanged. Its installed package resolves the core package as a separate
dependency.

See the {repo}`OpenUSD adapter guide <docs/usd-adapter.md>` for its build and API details.
