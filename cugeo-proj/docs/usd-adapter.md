<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# OpenUSD export adapter

`cugeo-proj-usd` exports coordinates transformed by cugeo-proj to OpenUSD
assets. Build the optional native integration separately from the coordinate
engine. The CUDA build provides the public C++ export and assembly APIs;
the host-only configuration builds authoring and validation tests, not the
adapter library or installable package.

| Public API | Output or operation |
| --- | --- |
| `PointTileExporter` | Projected or geocentric point tiles |
| `PointTilePipeline` | Bounded asynchronous point-tile export |
| `MeshTileExporter` | Projected or geocentric triangle meshes |
| `CurveTileExporter` | Projected or geocentric basis curves |
| `PointInstancerTileExporter` | Projected or geocentric instance positions with external prototypes |
| `EllipsoidPatchExporter` | Coordinate-only WGS 84 ellipsoid patches |
| `assemblePointTiles`, `publishPointTilePackage` | Assemble point tiles into a root or publish a package |

Export requires a CUDA-enabled cugeo-proj build, a CUDA toolkit and device,
and the pinned Exchange/OpenUSD dependencies below. Coordinate operations must
match the supported plan and height policies described in each section. CUDA
operations marked `implemented-unqualified` are not qualified by a successful
build alone.

## Dependencies and host validation

The pinned configuration uses:

- OpenUSD Exchange SDK 3.0.0;
- OpenUSD 26.08;
- NVIDIA's `usd-minimal` monolithic, Python-free flavor;
- release configuration on manylinux 2.35 x86_64; and
- the current release build of `libcugeo_proj.so`.

Exact package identities and the reviewed Exchange source commit are recorded
in [`integrations/usd/dependency-lock.json`](../integrations/usd/dependency-lock.json).

Provision the binary SDK without modifying the sibling source-reference
checkout. Run the installer from a disposable copy of NVIDIA's
`usd-exchange` 3.0.0 source and direct both outputs into this repository's
ignored `.deps` directory:

```bash
./integrations/usd/install-sdk.sh /path/to/usd-exchange-3.0.0
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

The wrapper reads `dependency-lock.json`, verifies the source checkout's exact
commit, and invokes NVIDIA's Packman-backed `install_usdex`. Its expanded
command is:

```bash
PM_PACKAGES_ROOT="$PWD/.deps/usdex/packman-cache" \
  /path/to/usd-exchange-3.0.0/repo.sh install_usdex \
  -c release \
  --staging-dir "$PWD/.deps/usdex/3.0.0-usd-minimal-26.08/staging" \
  --install-dir "$PWD/.deps/usdex/3.0.0-usd-minimal-26.08/runtime" \
  --usd-flavor usd-minimal \
  --usd-version 26.08 \
  --python-version 0 \
  --version 3.0.0
```

Build cugeo-proj and run the CPU-only native smoke and `usdchecker` validation:

```bash
PATH="$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin:$PATH" \
  cargo build --locked --release
cmake -S . -B build/core-package \
  -DCUGEO_PROJ_LIBRARY_FILE="$PWD/target/release/libcugeo_proj.so" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/core-install"
cmake --install build/core-package
cmake -S integrations/usd -B build/usd-host \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/core-install" \
  -DCUGEO_PROJ_USD_ENABLE_CUDA=OFF
cmake --build build/usd-host --parallel 8
ctest --test-dir build/usd-host --output-on-failure
```

The smoke test links cugeo-proj, Exchange, and the matching OpenUSD distribution.
It authors a named `UsdGeomPoints` prim below an fp64 translated Xform, saves a
USDC asset, discards the in-memory stage, reopens it, and checks its geometry,
IDs, extent, stage metrics, Kind, file format, and exact double origin. The
validation tests run the `usdchecker` supplied by the pinned OpenUSD package.
Exchange 3.0.0 does not install a CMake package-version file, so the smoke
checks `usdex::core::version()` against `3.0.0` at runtime.
The checker uses the full staging plugin tree because the deliberately reduced
runtime bundle does not contain validator-registration metadata; any checker
stderr is treated as a test failure.

## CRS metadata

The adapter authors standard `UsdGeom` assets and records coordinate-operation
and representation metadata in its own dictionaries. It does not author a CRS
schema binding for either the draft OpenUSD CRS proposal or the NVIDIA
geospatial schema. Consumers can use the baked target coordinates without a
CRS plugin, but must use the recorded metadata to interpret them.

## Point tiles

The separately built `cugeo_proj_usd` library implements:

- exact logical-plan/prepared-artifact fingerprint agreement and an optional
  fail-closed CUDA qualification requirement;
- any current two-dimensional cugeo-proj plan whose explain record declares a
  linear projected target, including distinct authoritative X/Y unit-to-metre
  factors;
- the exact forward EPSG:4979-to-EPSG:4978 profile and the distinct
  EPSG:4326-, EPSG:3857-, and selected EPSG:32631-plus-explicit-zero-height
  profiles through
  `exportGeocentricTile`, with context-bound prepared-artifact evidence and
  unambiguous ECEF-to-USD axis metadata;
- either default ECEF-axis rebasing or a caller-selected WGS 84 geodetic-anchor
  ENU point representation, with fp64 ECEF origin/basis metadata and an exact
  local-ENU-to-ECEF root matrix;
- zero or caller-supplied metre Z without claiming a vertical datum;
- GPU bounds, deterministic bounds-centre or explicit fp64 origin, metre
  conversion, local float3 packing, and observed reconstruction error;
- reject or stable GPU drop compaction with caller IDs or original row indices;
  caller-authored point IDs must remain unique after compaction and are checked
  before an OpenUSD stage is created;
- asynchronous device-to-pinned-host copies followed by foreign
  `VtVec3fArray`/`VtInt64Array` leases, with slot reuse refused until OpenUSD
  detaches;
- a bounded `PointTilePipeline` with exactly two or three independent staging
  slots, mandatory shared ownership of borrowed CUDA/cugeo-proj resources,
  descriptor snapshots, submission backpressure, and separate device-copy and
  persisted-asset ticket states; and
- destination-bound sibling-temporary save/reopen followed by same-filesystem
  atomic publication of one USDC tile, with explicit fail, exact-byte reuse,
  replace, crash-cleanup, and opt-in file-plus-directory durability policies;
- inspection and compatibility checks for already-published point tiles;
- a lightweight assembly root with relative payload arcs, assembly Kind,
  aggregate counts/bounds, and one semantic operation fingerprint; and
- sibling-temporary publication of the root after an unloaded reopen check; and
- whole-directory root-plus-tile publication using deterministic tile names,
  byte verification, a destination-bound temporary marker, a full-payload
  reopen, one same-filesystem directory rename, and an opt-in durability
  boundary covering every copied tile, the root, both package directories,
  and the published parent entry.

The CPU assembly fixture reruns root assembly in a subprocess capped by a 1 KiB
file-size limit, so a mid-save write failure must leave neither a published
root nor a reserved root temporary. The live fixture checks exact-byte tile
reuse and replacement. The bounded pipeline's live fixture submits three tiles
through two slots on three distinct streams and workspaces, checks both
completion phases, injects a pre-device failure and a post-device
representation failure, then reuses a slot and verifies retained-owner
teardown. Tile and assembly-root OpenUSD authoring share one adapter-library
lock while GPU work and pinned transfers may overlap. CRS-library root binding
is not implemented.

`PointTilePipeline::submitTile` and `submitGeocentricTile` require a non-null
`std::shared_ptr<const void>` whose object jointly retains the logical plan,
prepared transform, workspace, stream, and every device allocation referenced
by the submitted descriptors. The pipeline copies the descriptor structs, not
their buffers. `PointTileExportTicket::waitForDeviceCopy` releases the caller
from the CUDA/workspace-use phase; `wait` additionally requires successful USD
persistence and returns the final result. After completion,
`completionLatencyMilliseconds` reports that ticket's own accepted-submission
through persistence latency; it does not include backpressure incurred while
submitting later tiles. Dropping a ticket does not cancel a job or shorten its
resource lifetime, and destroying the pipeline drains all accepted work.

With `PointTileOptions::collectTimings = true`, every successful
`PointTileResult` also returns non-persisted timing telemetry:
CUDA-event durations for setup, projection, GPU representation, and
device-to-host transfer, plus wall-clock durations for authoring-lock wait,
pre-save USD authoring, USDC save, publication/reopen, and total export. These
are joined by a separate durability duration when
`PointTileOptions::publicationDurability` is `dataAndDirectory`. The result's
`publicationDurable` flag is set only after the completed temporary file and
the final directory entry have both been flushed successfully. These values
are observations for a caller's benchmark identity packet; they are not
written into the asset, so timing noise cannot change deterministic content or
break exact-byte resume checks. The compiled live fixture validates that every
field is finite and non-negative in the CUDA fixture.
Collection defaults off so production exports do not record the four extra
CUDA timing boundaries or invoke the additional host clocks.

On an Ada (`sm_89`) GPU, build the CUDA path and run its tests with:

```bash
PATH="$HOME/.rustup/toolchains/1.85.1-x86_64-unknown-linux-gnu/bin:$PATH" \
CUGEO_PROJ_CUDA_ARCHS=89 \
CUDACXX=/usr/local/cuda/bin/nvcc \
  cargo build --locked --release --features cuda
cmake -S . -B build/core-cuda-package \
  -DCUGEO_PROJ_LIBRARY_FILE="$PWD/target/release/libcugeo_proj.so" \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/core-cuda-install"
cmake --install build/core-cuda-package
cmake -S integrations/usd -B build/usd-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/core-cuda-install"
cmake --build build/usd-cuda --parallel 8
ctest --test-dir build/usd-cuda --output-on-failure
```

The build also produces `cugeo_proj_usd_point_pipeline_benchmark`. It compares the
same device-resident batches through a single synchronous staging slot and the
two-slot pipeline, alternates A/B order, requires byte-identical USDC outputs,
and emits an identity record, every raw paired sample, stage sums, first-tile
latency, output bytes/throughput, and median/p97.5 summaries as JSON Lines.
The identity binds the adapter CUDA source/header and build-manifest digests,
the benchmark source digest, configured adapter architectures, output
filesystem/device, USDC encoding, pinned-memory policy, serialized writer
count, selected storage-sync boundary, and selected validation policy. The
optional `strict` validation mode uses all validators discovered by the pinned
OpenUSD plugin tree except its root-package-only validator, rejects warnings as
well as errors, hashes the sorted validator names into the identity record, and
reports `validation_ms_sum` separately. Validation runs only after every tile
in a strategy has persisted, so it cannot race the serialized OpenUSD writer;
first-tile latency remains explicitly bounded through reopen while total wall
time extends through strict validation. A durable, strictly validated
release-evidence sampling run is:

```bash
mkdir -p "$PWD/.baselines/usd-point-pipeline"
CUGEO_PROJ_USD_BENCHMARK_POWER_CLOCK_CONTROLS='<recorded GPU controls>' \
PXR_PLUGINPATH_NAME="$PWD/.deps/usdex/3.0.0-usd-minimal-26.08/staging/target-deps/usd/release/lib/usd" \
  build/usd-cuda/cugeo_proj_usd_point_pipeline_benchmark \
  "$PWD/.baselines/usd-point-pipeline/output" 262144 16 20 102 \
  data-and-directory strict \
  > "$PWD/.baselines/usd-point-pipeline/results.jsonl"

uv run --extra test python tools/validate_usd_benchmark.py \
  "$PWD/.baselines/usd-point-pipeline/results.jsonl" \
  --require-accepted
```

The final arguments are independently selectable:
`none|data-and-directory` for storage synchronization and `disabled|strict`
for USD Validation. Strict mode fails when no validator metadata is found,
which prevents a reduced runtime plugin tree from being mistaken for a real
validation run. CTest exercises the pinned 27-rule validation profile against
conforming point, mesh, and curve assets plus a deliberately invalid stage without
requiring a GPU.

The evidence validator checks the JSON Schema, record ordering, balanced A/B
sequence, byte equivalence, embedded plan/prepared identity, source and manifest
digests, and recomputes every summary value from the raw samples. Its optional
`--require-accepted` mode additionally requires a formal qualified record,
durable and strict-validation boundaries, measured peak host and process-specific
device memory, recorded power/clock controls, and non-regressing median and
marginal-p97.5 ratios.
The benchmark always records Linux process high-water RSS and a baseline plus
minimum device-wide CUDA free-memory observation at preparation and paired-run
boundaries. The latter detects device memory pressure but is not mislabeled
as this process's peak allocation. On Linux it also dynamically loads NVML v3 and
records the maximum `usedGpuMemory` reported for the benchmark PID at the same
boundaries. This is a valid peak for the benchmark's preallocated CUDA path,
whose contract forbids enqueue-time allocation. If NVML, process visibility,
or per-process memory reporting is unavailable, the identity says so and
release acceptance fails closed rather than substituting the device-wide value.
Set `CUGEO_PROJ_USD_BENCHMARK_POWER_CLOCK_CONTROLS` to the actual persistence,
power-limit, application-clock-lock, and observed clock state captured for the
run. Leaving it unset records `unrecorded`, which remains valid preflight data
but is rejected by release acceptance.

The identity record says only whether the sampling floor was met; it is not an
acceptance verdict. A sampling-floor record fails schema validation unless the
configured adapter architectures match the checked-in build manifest; focused
single-architecture builds remain useful for development samples. GPU/driver/
toolkit/compiler and plan/prepared identities, output validation, named storage,
clock policy, sanitizer results, peak-memory measurement, and the distinct
point-strategy and overlap comparisons still have to be reviewed together. A
composite CPU PROJ-to-USD measurement is optional context,
not a release gate: projection correctness is inherited from cugeo-proj's
operation-level PROJ and independent-oracle tests, and PROJ does not define a
standard USD-authoring path.
The executable returns 77 with an explicit unavailable record when no CUDA
driver/device can be used; that record preserves both requested storage-sync
and validation policies, so an unavailable strict/durable run cannot be
confused with the default no-validation/no-flush run.

## Point representation strategy benchmark

`cugeo_proj_usd_point_strategy_benchmark` supplies the non-overlapped comparison
that complements the tiled pipeline benchmark. One cyclically rotated round
authors byte-identical minimal USDC through four modes:

- owned `VtVec3fArray` construction from identical preprojected pageable host
  points;
- a foreign `VtVec3fArray` view of identical preprojected pinned points;
- cugeo-proj, pageable device-to-host transfer, CPU rebase/float packing, and an
  owned array; and
- cugeo-proj, GPU bounds/rebase/float packing, pinned transfer, and a foreign
  array.

Planning, allocation and initial input upload stay outside the timed boundary.
The raw records separate projection, transfer, representation, array
construction, Exchange authoring, USDC save and reopen; wall time includes the
complete selected route. The validator checks the JSON Schema, exact cyclic
order, identical output within and across samples, embedded plan/prepared and
GPU runtime identities, current benchmark/schema/adapter digests, and recomputes
median and marginal-p97.5 ratios. Formal acceptance requires the full sampling
floor, the manifest release architecture set,
recorded power/clock controls, and no median or p97.5 regression in either
paired comparison.

For a development run:

```bash
build/usd-cuda/cugeo_proj_usd_point_strategy_benchmark \
  /tmp/cugeo-proj-usd-point-strategy 262144 20 104 \
  > /tmp/cugeo-proj-usd-point-strategy.jsonl

uv run --extra test python tools/validate_usd_point_strategy_benchmark.py \
  /tmp/cugeo-proj-usd-point-strategy.jsonl
```

Development runs can compare foreign-array, pinned, and GPU-packed paths.
`--require-accepted` rejects incomplete records. The separate point-pipeline
benchmark covers overlap and sustained tiled throughput.

## Geometry performance benchmark

The CUDA build also produces `cugeo_proj_usd_u4_geometry_benchmark`. One rotated
round exports each geometry mode exactly once: triangle mesh, linear
curves, an external-prototype point instancer, and a coordinate-only WGS 84
ellipsoid patch. It emits every raw timing plus four per-mode median/p97.5
summaries and one host/device memory summary. Planning, allocation, and initial
input upload are outside the timed boundary; device projection, representation,
device-to-host transfer, Exchange authoring, save, publication/reopen, optional
durability, and optional strict validation are reported or included explicitly.

A development run uses the benchmark schema directly:

```bash
mkdir -p "$PWD/.baselines/usd-u4-geometry"
CUGEO_PROJ_USD_BENCHMARK_POWER_CLOCK_CONTROLS='<recorded GPU controls>' \
LD_LIBRARY_PATH="$PWD/.deps/usdex/3.0.0-usd-minimal-26.08/runtime/lib:$PWD/target/release:/usr/local/cuda/lib64" \
PXR_PLUGINPATH_NAME="$PWD/.deps/usdex/3.0.0-usd-minimal-26.08/staging/target-deps/usd/release/lib/usd" \
  build/usd-cuda/cugeo_proj_usd_u4_geometry_benchmark \
  "$PWD/.baselines/usd-u4-geometry/output" 262144 20 104 \
  data-and-directory strict \
  > "$PWD/.baselines/usd-u4-geometry/results.jsonl"

uv run --extra test python tools/validate_usd_u4_benchmark.py \
  "$PWD/.baselines/usd-u4-geometry/results.jsonl"
```

The validator checks the exact four-way rotation, output fingerprints, raw
summary arithmetic, both the projected and height-zero geocentric
plan/prepared identities, source and manifest digests,
validation/durability coherence, and peak-memory accounting. For a formal run,
add `--require-accepted` to the validator. Formal acceptance requires at least
20 warmups and 102 even samples per mode, durable
publication, strict validation, process-specific GPU memory, and recorded
power/clock controls. A sandboxed `no CUDA device` result is not meaningful on
the development machine; GPU runs must be launched with host-level device
access.

## Mesh tiles

The synchronous `MeshTileExporter` delegates vertex work to the same
capacity-bounded `PointTileExporter` implementation used for point tiles. The
shared path performs the selected fp64 cugeo-proj operation, row classification,
GPU bounds, metre normalization, local-origin rebasing, float3 packing, and
the device-to-pinned-host transfer. Mesh-specific work starts only after that
transfer.

`DeviceMeshTile::vertices.ids` is mandatory. Successful IDs are authored as
the vertex-interpolated `primvars:cugeo_proj:sourceVertexId` primvar and must be
unique within a tile. Meshes have reject-only row semantics: one null,
out-of-domain, numerical-failure, non-finite-Z, or non-representable vertex
fails the tile without topology repair or publication. The caller supplies
host topology, explicit source orientation, normal interpolation, optional
vertex or face-varying primary UVs, and optional material-bound face subsets.
Topology is copied and validated before GPU work. Every face has at least three
distinct in-range vertices, every vertex is referenced, and supplied subsets
must form one complete disjoint `materialBind` face partition.

Each `MeshFaceSubset` explicitly selects an inline or external material source.
The inline path accepts bounded linear-light base color, opacity, roughness,
and metallic inputs, then creates one dual-context OpenPBR material—with a
universal `UsdPreviewSurface` fallback—under the standard allocated `Looks`
scope. The external path requires an asset identifier plus an absolute material
prim path. It uses Exchange's reference helper to create a local material prim
under the same scope, preserving the referenced shader and texture network
instead of copying it into every tile. Both paths bind the local material
directly to the corresponding subset. Mixed inline/external partitions are
supported. Reopen validation resolves both rendering contexts, checks inline
interface values or the exact authored external reference as applicable, and
metadata records the material model plus the external asset/prim pairs.

External reuse does not transfer ownership of texture production or
geolocation into this adapter. The caller builds the shared library and its
image assets; cugeo-raster, which owns raster imagery, has no USD adapter
yet. `cugeo-proj-usd` only composes the supplied material network onto
coordinate/vector geometry. Styling and source-tag interpretation
also remain caller responsibilities. Strict validation uses the complete
installed Exchange runtime MaterialX library path together with the pinned
OpenUSD validator-registration tree.

OpenUSD Exchange authors right-handed non-subdivision meshes. A declared
left-handed input therefore has each face's winding reversed; face-varying UVs
are reversed over the same face ranges. Normals are always recomputed from the
final locally rebased float points through `usdex::core::computeMeshNormals`.
Faces that are degenerate under Exchange's final vector-area test after float32
representation are rejected before the helper can substitute a fallback
normal. The exporter requires Exchange's authored extent to be exactly the
extent independently recomputed from those final points, then saves, discards,
reopens, and rechecks topology, points, extent, IDs, normals, UVs, orientation,
subdivision policy, subsets, and effective materials.

Cross-tile seams use an explicit contract. A nonempty
`MeshTileOptions::seamGroup` requires `explicitOrigin`; every tile in that seam
group must use the identical fp64 origin. `validateMeshTileSeams` reopens the
published assets, requires that common origin and group, and rejects a repeated
stable vertex ID unless its local float point is bit-identical. It also fails
when the purported seam has no shared stable IDs. This makes a validated group
crack-free at shared vertices instead of treating a tolerance-sized mismatch
as success.

The CPU authoring fixture executes orientation/UV conversion, normals, extents,
partitioned material binding, exact inline PBR inputs, a mixed inline/external
partition, preservation of an externally referenced texture network, ID
persistence, save/reopen, strict USD Validation, `usdchecker`, a two-tile
positive seam case, and contradictory-seam/degenerate/topology/ID/material-
source/input failure cases. The CUDA fixture projects two adjacent WGS84
triangles into UTM zone 31N through the shared staging path and checks the same
contract after publication.

The mesh metadata dictionary is versioned separately by
[`integrations/usd/mesh-metadata-schema.json`](../integrations/usd/mesh-metadata-schema.json).

### Normalized source-feature metadata

Mesh and curve topology may optionally include `HostFeatureMetadata`. This is
the adapter boundary for OSM-like vector sources; it is deliberately not a PBF
or tag-semantics interface. The caller supplies one signed 64-bit feature ID per
mesh face or curve plus a strictly increasing catalog that exactly covers every
used ID. One catalog feature may own multiple triangulated faces or curve
elements. Tags are opaque strings stored in `std::map`, so keys are flattened
in deterministic lexical order without parsing or normalization.

When enabled, the geometry carries the uniform
`primvars:cugeo_proj:sourceFeatureId` primvar. The root metadata records the exact
catalog IDs, a tag count for each feature, and parallel flattened key/value
arrays under the policy
`opaque-caller-supplied-no-parsing-or-styling`. Empty ID and catalog arrays
disable the feature contract together. Partial metadata, wrong element counts,
out-of-order catalog IDs, missing or unused features, empty keys, or embedded
NULs fail before projection and publication. Save/reopen verification requires
both the primvar and catalog to persist exactly.

OSM/PBF parsing, topology construction, tag selection or interpretation,
materials, extrusion, and elevation semantics remain upstream responsibilities.
The CPU fixtures exercise positive mesh and curve catalogs plus malformed
inputs. The full projected CUDA fixtures author and reopen the same contract.

### Overlay presentation contract

Mesh and curve exports accept an optional `OverlayPresentation` descriptor.
OpenUSD has no renderer-independent geometry depth-bias property, so the
adapter does not claim portable rendering behavior and never moves vertices or
changes the coordinate operation. The default policy is `none`. The only
active policy, `consumerDefinedDepthBias`, requires a nonempty consumer name
and at least one nonzero finite constant or slope-scale factor. That consumer
owns the factors' sign, scale, render-pass interpretation, and application.

Every mesh and curve asset records the selected policy, consumer, and factors,
plus the invariants `overlayAffectsAuthoredGeometry = false` and
`overlayElevationSemantics = "none"`. Save/reopen verification requires those
values to survive exactly. The strict mesh and curve metadata schemas reject a
disabled policy carrying bias state and an active policy without an identified
consumer or nonzero factor. The CPU mesh fixture proves that an active hint
persists while the authored points remain exact, and exercises malformed and
non-finite descriptors. The common helper and schemas cover both geometry
types; the curve and mesh exporter fixtures cover their complete CUDA paths.

Coordinate-only ellipsoid patches deliberately expose no active overlay
option. Their schema fixes the same metadata fields to the disabled values, so
an imagery or terrain consumer cannot accidentally reinterpret presentation
bias as ellipsoidal or orthometric height.

## Coordinate-only ellipsoid patches

`EllipsoidPatchExporter` is the coordinate-only Earth-surface specialization
of the mesh path. It accepts an explicit WGS 84 geographic rectangle, a
positive surface-to-triangle chord-error tolerance, and a stable-ID namespace.
Antimeridian crossing is never inferred: a crossing rectangle sets
`crossesAntimeridian = true` and supplies an east longitude numerically below
its west longitude. A span of 360 degrees is rejected because its duplicated
longitude seam needs a separately specified closed-surface topology.

The tessellator chooses longitude and latitude segment counts from the patch
extent and requested error. For the height-zero WGS 84 ECEF parameterization
`F(lambda, phi)`, the WGS 84 eccentricity and
`1 - e^2 sin(phi)^2 >= 1 - e^2` give a conservative global operator-norm
Hessian bound below `16*a`, where `a = 6378137 m`. Linear interpolation over
a parameter triangle is therefore bounded by
`8*a*(deltaLambda^2 + deltaPhi^2)`. The implementation gives each angular
direction half the requested budget, records the smaller bound produced by
the actual integral segment counts, and fails before device work when the
required vertices exceed the constructor capacity. This is deliberately a
conservative analytic declaration rather than a sampled-error claim.

Generated longitudes are canonicalized to `[-180, 180)`. Each included pole
is collapsed to one vertex, preventing zero-area polar fans. Triangle winding
faces outward, all faces are triangles, normals are recomputed from the final
local float points, and no UV, texture, material, raster-geolocation, or
elevation field can enter this API. Raster surface tessellation and imagery
belong to cugeo-raster, which has no USD adapter yet.

The exporter preallocates its longitude, latitude, and stable-ID device arrays
and matching pinned host arrays during construction. After complete region,
topology, plan, qualification, output, and context validation, it enqueues the
three host-to-device copies on the caller stream. It then invokes the exact
registered forward-only
`EPSG:4326 + explicit ellipsoidal height zero -> EPSG:4978` operation and the
existing mesh bounds/rebase/float3/pinned-host authoring path. There is no
intermediate height array and no alternate CPU or projection fallback.
If a later CUDA operation fails after those uploads were submitted, the error
path drains the caller stream before the reusable pinned input is exposed to a
subsequent export.

The versioned
[`ellipsoid-patch-metadata-schema.json`](../integrations/usd/ellipsoid-patch-metadata-schema.json)
keeps three error categories independent:

- the coordinate-operation budget is 1 micrometre, but is labelled
  `unverified` unless the exact CUDA artifact and runtime configuration are
  qualified;
- the requested and conservative surface-to-chord bounds describe
  tessellation only; and
- the measured horizontal/vertical local-float errors plus their conservative
  3D combination describe USD reconstruction only.

The CPU fixture covers tolerance-driven refinement, sampled antimeridian
deviation, both polar caps, outward nondegenerate winding, deterministic seam
IDs, invalid region/capacity failures, save/reopen, strict USD Validation, and
`usdchecker`. A live fixture checks qualification fail-closed
behavior, the pinned upload and geocentric path, a host PROJ oracle, reopened
world reconstruction, absence of raster properties, and the three metadata
error categories. Formal numerical and performance qualification are separate
gates.

## Curve tiles

`CurveTileExporter` uses the shared projection path.
`DeviceCurveTile::controlPoints` follows the same device fp64 descriptor and optional height policies as point and mesh export;
its IDs are mandatory, unique int64 values persisted as the vertex-interpolated
`primvars:cugeo_proj:sourceControlPointId` primvar. Every failed or
non-representable control point rejects the tile. Compaction is intentionally
unavailable because silently changing curve counts would change topology.

One `HostCurveTopology` describes one `UsdGeomBasisCurves` prim. Linear curves
require no basis and accept nonperiodic or periodic wrap. Cubic curves require
Bezier, B-spline, or Catmull-Rom basis; B-spline and Catmull-Rom additionally
accept pinned wrap. Per-curve counts and the sum of all control points are
validated before projection. Bezier count congruence and minimum counts for
every type/basis/wrap combination follow the pinned Exchange implementation.
A source batch mixing type, basis, or wrap must be split into separate prims.

Optional widths are finite nonnegative diameters in metres because the output
stage is a metre stage. Their constant, uniform, varying, or vertex
interpolation must have the exact topology-derived cardinality. Optional
ribbon normals accept uniform, varying, or vertex interpolation and must be
finite unit vectors already expressed in target USD X/Y/Z. The adapter does
not apply an invented normal transform across a nonlinear coordinate
operation. Supplying normals deliberately authors oriented ribbons; omitting
them leaves tube rendering semantics. Varying data on pinned curves is rejected
to match the pinned OpenUSD/Exchange limitation.

The Exchange linear/cubic helpers author topology, primvars, and extent. The
adapter saves, discards, reopens, and checks counts, points, type, basis, wrap,
widths, normals, IDs, right-handed ribbon orientation, and an extent recomputed
from the reopened schema. The CPU fixture covers linear and Bezier ribbons and
a pinned B-spline tube, strict USD Validation, `usdchecker`, and malformed
counts/interpolations/values/IDs. A live fixture projects WGS84
control points into UTM zone 31N and authors both a linear tube and Bezier
ribbon through the shared CUDA staging path.

The curve metadata dictionary is versioned separately by
[`integrations/usd/curve-metadata-schema.json`](../integrations/usd/curve-metadata-schema.json).

## Point instancers

`PointInstancerTileExporter` exports instance positions using the same device descriptors, height policies, fp64 cugeo-proj
execution, metre normalization, fp64-origin rebasing, local float3 packing,
and pinned-host ownership path as point, mesh, and curve export. One failed or
non-representable position rejects the whole tile; instance arrays are never
silently compacted or reindexed.

`DevicePointInstancerTile::positions.ids` is mandatory and becomes the
standard `UsdGeomPointInstancer::ids` attribute. The caller supplies an
ordered external-prototype catalog and one in-range prototype index per
instance. Each catalog entry has a unique canonical USD name, a nonempty asset
path, and an absolute variant-free source prim path. The adapter authors the
prototype references below the PointInstancer, preserves their relationship
order, and fails if a referenced prim does not compose. Asset paths are
authored unchanged, so callers control whether the dependency is portable and
relative or resolver-backed.

Optional orientations are per-instance unit `quatf` values in `(real, i, j,
k)` order, already expressed in target USD X/Y/Z. Optional scales are positive
finite target-frame float3 values. The adapter does not invent a nonlinear CRS
orientation transform. Source-frame orientation conversion, prototype choice,
styling, and OSM tag interpretation remain caller responsibilities.

OpenUSD Exchange 3.0.0 has no PointInstancer geometry helper, so this unit uses
Exchange for stage, naming, scope, transform, component, save, and diagnostic
conventions, and directly authors only the standard PointInstancer schema.
OpenUSD computes the full prototype-aware extent after positions, transforms,
and references compose. The adapter authors that extent, saves, discards,
reopens, and verifies positions, IDs, indices, prototype targets and
resolution, optional transforms, and exact recomputed extent. Returned and
persisted full geometry bounds are distinct from the position-only bounds used
to enforce coordinate quantization.

The CPU fixture covers two external prototypes, orientations, nonuniform
scales, stable identity, full extents, save/reopen, strict USD Validation,
`usdchecker`, and malformed catalog/index/orientation/scale/ID inputs. The live
fixture projects WGS84 instance positions into UTM zone 31N and checks
reconstruction plus the full persisted contract.

The metadata dictionary is versioned separately by
[`integrations/usd/point-instancer-metadata-schema.json`](../integrations/usd/point-instancer-metadata-schema.json).

## Installing the native CMake package

The CUDA build installs a separate `cugeo-proj-usd` CMake package; it does not
change the default cugeo-proj package or make OpenUSD a core dependency:

```bash
cmake --install build/usd-cuda --prefix "$PWD/build/cugeo-proj-usd-install"
```

An external CMake consumer uses the exported target and supplies the same
pinned Exchange dependency tree identified by `dependency-lock.json`:

```cmake
find_package(cugeo-proj-usd 0.1 CONFIG REQUIRED)
target_link_libraries(my_exporter PRIVATE cugeo::proj_usd)
```

```bash
cmake -S /path/to/consumer -B /path/to/consumer-build \
  -DCMAKE_PREFIX_PATH="$PWD/build/cugeo-proj-usd-install;$PWD/build/core-cuda-install" \
  -DCUGEO_PROJ_USDEX_DEPS_ROOT="$PWD/.deps/usdex/3.0.0-usd-minimal-26.08/staging/target-deps"
```

The adapter install contains its public headers and library, metadata schemas,
CUDA build manifest, dependency lock, and relocatable CMake target metadata.
It resolves the separately installed core package with
`find_dependency(cugeo_proj)`. It does not duplicate the core headers or shared
library. It does not
redistribute the Exchange/OpenUSD, CUDA, PROJ, or platform runtime libraries.
Applications must make the pinned Exchange runtime and its OpenUSD/TBB/
MaterialX dependencies available to the platform loader. CTest includes a
clean out-of-tree consumer that installs to a fresh prefix, verifies every
advertised point, mesh, curve, feature-metadata, point-instancer, ellipsoid, overlay,
publication, and pipeline header plus every metadata schema, rejects embedded
source-tree paths, configures through `find_package`, compiles the newer API
defaults, links, assembles two tile payloads through the public API, reopens
and checks their point coordinates, and passes the resulting root to the
pinned `usdchecker`.

The integration metadata contract is
[`integrations/usd/metadata-schema.json`](../integrations/usd/metadata-schema.json),
the mesh-tile contract is
[`integrations/usd/mesh-metadata-schema.json`](../integrations/usd/mesh-metadata-schema.json),
the curve-tile contract is
[`integrations/usd/curve-metadata-schema.json`](../integrations/usd/curve-metadata-schema.json),
the point-instancer contract is
[`integrations/usd/point-instancer-metadata-schema.json`](../integrations/usd/point-instancer-metadata-schema.json),
and the assembly-root contract is
[`integrations/usd/root-metadata-schema.json`](../integrations/usd/root-metadata-schema.json).
The assembler validates every input tile before it authors a root. Tiles must
agree on the full operation and representation contract: exact plan and
prepared-artifact evidence, cugeo-proj ABI/version, CUDA qualification policy and
result, axis mapping, horizontal units, height policy, invalid-row policy,
host-array storage, and requested quantization tolerance. The root records
the canonical source and target CRS strings extracted from the validated plan,
those authoritative fields, and the worst observed horizontal and vertical
quantization errors across its tiles. A matching semantic fingerprint alone is
deliberately insufficient. Tile inspection also checks the persisted asset
rather than trusting its dictionary: USDC/Z-up/metre stage identity, component
Kind, pure double-translation origin, exactly one direct `UsdGeomPoints`, point
and ID counts, unique authored IDs, exact local extent, and reconstructed world
bounds within the recorded horizontal/vertical quantization errors must all
agree before a root can be published. Each tile also persists its exact local
extent and either the min/max of authored stable IDs or an explicit implicit
zero-based source-row range; the assembler recomputes and checks that summary.
Benchmark JSONL records are defined by
[`integrations/usd/benchmark-schema.json`](../integrations/usd/benchmark-schema.json).
The adapter kernel build/resource record is
[`integrations/usd/adapter-cuda-manifest.json`](../integrations/usd/adapter-cuda-manifest.json),
validated by
[`integrations/usd/adapter-cuda-manifest-schema.json`](../integrations/usd/adapter-cuda-manifest-schema.json).
It records the source-only default `sm_75`, `sm_89`, `sm_90`, `sm_100`, and
`compute_75` target contract. It does not record a compiled artifact, resource
inspection, or live adapter execution result. Its source closure covers the pack kernels,
descriptor validation, exporter, bounded pipeline, assembler/publication,
authoring lock, strict validation helper, public headers, schemas,
build/package configuration, and dependency lock. The declared CMake
architectures are checked against the canonical CUDA build contract.
The adapter derives target units from cugeo-proj plan evidence and does not expose
a caller-controlled scale that could contradict the selected operation.

## Geocentric coordinate operations

cugeo-proj provides explicit coordinate-operation profiles for geocentric
export. The `cugeo/proj/geocentric.h` surface represents the exact EPSG:9602 conversion
between WGS 84 geographic 3D (EPSG:4979, longitude/latitude/ellipsoidal height)
and WGS 84 geocentric (EPSG:4978, ECEF X/Y/Z), a distinct EPSG:4326
zero-height promotion, a staged inverse-EPSG:1024-plus-EPSG:9602 profile
from EPSG:3857 to EPSG:4978, and a staged inverse-EPSG:9807-plus-EPSG:9602
profile from the selected EPSG:32631 UTM zone 31N corpus to EPSG:4978. Plan
creation retains each selected PROJ operation,
uses no network or ballpark fallback, and exposes the same explicit CUDA
context, stream, workspace, completion, validity, and row-status contracts as
the other native operations.

The optional USD integration consumes that contract directly through
`PointTileExporter::exportGeocentricTile`. The adapter does not perform its own
geodetic math: it passes three device ordinates to the forward geocentric
operation and uses the resulting ECEF X/Y/Z metre buffers for GPU bounds and local fp32
packing. By default it stores their bounds-centre as the double root translation
and records ECEF-axis representation. Point output may instead select
`GeocentricLocalFramePolicy::eastNorthUp` together with
`OriginPolicy::geodeticAnchor` and a `Wgs84EnuAnchor`.
`makeWgs84EnuFrame` delegates host preparation to the core
[WGS84 local-frame API](cpp-api.md#wgs84-local-coordinates),
preserving its canonical angles and ordered basis. The GPU then subtracts
the derived fp64 ECEF anchor and rotates each delta into East/North/Up before
the float32 cast. The root stores the exact fp64 local-ENU-to-ECEF matrix, and
metadata stores the frame policy, geodetic anchor, ECEF origin, and basis rows.
This is a representation of the same EPSG:4978 result, not a new coordinate
operation or a vertical datum. ENU output is point-only; mesh, curve,
instancer, and ellipsoid-patch exports retain the default ECEF-axis frame.

Heightless longitude/latitude input uses the separate
`constantEllipsoidalHeightToEcef` adapter policy and registered
`epsg-4326-height-zero-to-epsg-4978` cugeo-proj profile. That profile consumes two
device ordinates and injects the fixed zero-metre ellipsoidal height inside the
selected coordinate operation; the adapter neither allocates nor fills a Z
buffer. It records both `constant-ellipsoidal-height-to-ecef` and the required
zero-valued `constantEllipsoidalHeightMetres` in USD metadata. This supports the
common raster/OSM "on the ellipsoid" case without assigning a vertical datum to
EPSG:4326. Arbitrary constants are deliberately unsupported.

Heightless Web Mercator input selects the separate registered
`epsg-3857-height-zero-to-epsg-4978` profile with the same adapter policy. The
workspace reserves two fp64 intermediate ordinates and one status byte per row
before enqueue. Execution applies the implemented inverse EPSG:1024 CUDA
kernel, preserves its row failures, then applies the height-zero EPSG:9602
terminal kernel on the same caller stream. The adapter supplies only the
two source device buffers: it performs no host fallback, device allocation, or
intermediate transfer. Its metadata records the complete
`EPSG:3857 easting,northing -> EPSG:4326 longitude,latitude -> ECEF X,Y,Z -> USD
X,Y,Z` axis chain. Heightless EPSG:32631 uses the same adapter path with the
existing fp64 UTM inverse kernel, an exact recovered zone-domain guard, and a
separately registered UTM-to-geographic-to-ECEF identity. Other
projected-to-ECEF pairs are unsupported.

All four geocentric profiles are `implemented-unqualified`. The CUDA inverse
uses a closed-form latitude and normalized direction components for height
recovery. Preparation calibrates separate ordinary-normalization and polar-height
facts against the selected linked PROJ operation. Inverse agreement is measured
in ECEF metres against that operation's answer. Inverse admission uses the
registered component, radius, and recovered-height limits, including the exact
polar-axis exception. The
native harness covers profiles 2, 3, and 4's canonical unused-Z descriptor,
rejection of a populated Z descriptor, zero rows, overlap rejection,
status/validity behavior, PROJ-host-oracle comparison, non-default-stream
execution, and graph replay. EPSG:4326, EPSG:3857, and EPSG:32631 stay
two-dimensional: their separately selected profiles explicitly inject zero
ellipsoidal height rather than assigning meaning to a third input ordinate.

Geocentric qualification uses its own evidence kind. The record requires all
five public profile/direction cases, the one-micrometre ECEF bound, complete row
semantics, and source, library, and runtime configuration agreement. Projection
or Helmert evidence cannot qualify the USD surface-embedding path.

The same full live corpus can be rerun during development without weakening
that rule:

```bash
python3 tools/qualify_geocentric.py --preflight \
  --library target/release/libcugeo_proj.so
```

This mode prints `qualification_status: preflight-only`, records whether the
tree is dirty, and never writes a qualification file. Omitting `--preflight`
requires a clean committed tree and binds the emitted record to the exact
loaded DSO, embedded all-CUDA source digest, geocentric translation-unit
manifest, registry, PROJ database, and CUDA runtime configuration.

The separate device-resident performance harness covers the same five public
profile/direction cells over representative and adversarial corpora. PROJ is
used only as the untimed correctness oracle. Planning, allocation, transfers,
and result materialization occur outside the CUDA-event interval; the measured
boundary is native enqueue through completion on one non-default stream with
preallocated buffers and workspace. The record includes every raw round and is
checked by an independent validator that recomputes the exact ten-case matrix,
cyclic order, nearest-rank median and p97.5, throughput, status totals,
one-micrometre ECEF bound, quiet-NaN failures, validity propagation, and
source, qualification, library, and runtime configuration bindings.

The preflight mode is for local development. It does not create release
evidence or qualify a CUDA runtime configuration.

```bash
python3 tools/benchmark_geocentric.py --preflight \
  --preflight-output /tmp/cugeo-proj-geocentric-performance.json \
  --library target/release/libcugeo_proj.so

python3 tools/validate_geocentric_benchmark.py \
  /tmp/cugeo-proj-geocentric-performance.json
```

Formal generation omits `--preflight`, supplies
`--qualification .local-evidence/geocentric-qualification.json`, and writes to
`.local-evidence/geocentric-performance.json`. Acceptance additionally uses
`--qualification ... --require-accepted` on the validator. Both tools fail
closed unless the record and numerical qualification identify the same clean
commit, exact DSO bytes, source bundle, and CUDA runtime configuration.

`assemblePointTiles` exposes existing-output behavior. Its default
is fail-closed; `verifyAndReuse` reopens an existing root with payloads unloaded
and checks stage metrics, Kind, exact aggregate metadata, and canonical targets
for every relative payload before treating it as a resumable result.
`replace` authors and reopens a sibling temporary root before the same-filesystem
rename. Non-replacement root publication uses a same-directory hard link, so a
path that appears after validation wins instead of being overwritten. A
contended-writer fixture requires exactly one successful publisher. This is the
lower-level root-file path; package publication adds a separate directory-level
transaction. `PublicationDurability::dataAndDirectory` additionally flushes
the completed temporary root before publication and its parent directory after
the final name and temporary cleanup are installed; unsupported platforms fail
closed rather than silently weakening the request.

`publishPointTilePackage` supplies that whole-directory path when the final
directory is absent. It copies ordered inputs to deterministic package names,
verifies every copied byte, builds and fully opens the payload composition in a
marked sibling temporary, then publishes with one rename. An existing package
can only fail or pass exact byte/root/payload verified reuse. Nonempty directory
replacement is refused because it is not a one-rename atomic operation.
On Linux the publication uses `renameat2(RENAME_NOREPLACE)`, so even an output
created during conversion cannot be overwritten; unsupported platforms fail
closed unless their native rename already provides no-replace behavior.
The destination-bound ownership marker lives beside the temporary directory
and remains present across the rename, so a crash cannot strand an unmarked
temporary. Under application-level exclusion,
`cleanupPointTilePackageTemporary` removes a recognized pre-rename temporary
plus marker, or retires a recognized post-rename marker without touching the
published package. With `dataAndDirectory`, marker creation is durable before
payload work starts; every copied tile and root file plus the `tiles` and
package directories are flushed before the rename, and the parent directory is
flushed after publication and marker retirement.
