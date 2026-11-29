<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rasterio compatibility qualification contract

An engineer qualifying a raster workflow must establish both its public Python
behavior and its independent pixel result. This contract defines the finite
evidence required for that claim. It establishes no delivered shared harness,
complete Rasterio compatibility, performance guarantee or production approval.
The [Python reference](python-api.md) and [capability matrix](capabilities.md)
describe delivered operations. This engineering contract stays outside the
published-page selection in [conf.py](conf.py).

## Reference environment

Rasterio defines ordinary Python call, container, rank, type, error and warning
observations. GDAL 3.8.4 defines raster pixels, georeferencing and stored metadata;
an owning contract identifies any intentional difference or independent model.
Neither reference is a product build prerequisite, runtime dependency or fallback.

The shared reference baseline is a source build of Rasterio 1.4.4 against GDAL
3.8.4, verified on Linux x86_64 with CPython 3.12.3 and PROJ 9.4.0. The
[released source distribution](https://pypi.org/project/rasterio/1.4.4/#files)
`rasterio-1.4.4.tar.gz` has SHA-256
`c95424e2c7f009b8f7df1095d645c52895cd332c0c2e1b4c2e073ea28b930320`.
The complete baseline Python package set pins:

| Role | Packages |
| --- | --- |
| Reference and arrays | Rasterio 1.4.4, NumPy 2.2.6, affine 3.0.1, attrs 25.3.0 |
| Reference dependencies | certifi 2025.10.5, click 8.1.8, click-plugins 1.1.1.2, cligj 0.7.2, pyparsing 3.2.3 |
| Source build | Cython 3.1.6, setuptools 75.8.0, wheel 0.45.1, pip 25.0.1 |

The source build uses GCC/G++ 13.3.0 with the pinned build tools and complete
dependencies installed in the private reference environment. Build isolation
and dependency resolution are disabled for this install. With
`REFERENCE_PYTHON` naming that environment's interpreter and `RASTERIO_SOURCE`
the hash-verified extracted source directory, the build and dependency check are:

```console
GDAL_CONFIG=/usr/bin/gdal-config uv pip install --python "$REFERENCE_PYTHON" \
  --no-build-isolation --no-deps "$RASTERIO_SOURCE"
uv pip check --python "$REFERENCE_PYTHON"
```

The dependency check must pass before reference operations. Isolated builds
that resolve different build dependencies do not reproduce this environment.

The native baseline uses Ubuntu packages `libgdal-dev` and `libgdal34t64`
`3.8.4+dfsg-3ubuntu3`, `libproj25` and `proj-data` `9.4.0-1build2`,
libtiff `4.5.1+git230720-4ubuntu2.5` and libgeotiff `1.7.1-5build1`.
Its `proj.db` SHA-256 is
`153ec8cd6041a94c5dda34bc517e0c6c7dda341720c467f3d157619a62527322`;
database layout is 1.3, EPSG is v11.004 and PROJ_DATA metadata is 1.17.
These test-environment pins change no product toolchain floor.

Build provenance must retain the source URL/hash, build command, compiler and
flags, Python ABI, dependency artifact hashes, package lock, native package
identities, extension and loaded GDAL/PROJ library hashes. Build against the
selected `gdal-config`; inspect runtime versions and resolved libraries rather
than trusting a package label. A prebuilt Rasterio wheel linked to another GDAL
is a different reference and cannot supply this baseline's results. Rebuilding
with different artifacts requires explicit requalification and a new recorded
environment identity, never an automatic pin refresh.

Reference operations set `PROJ_NETWORK=OFF` and bind the PROJ search path to a
verified private data directory. Record its complete file/hash inventory,
database metadata, required grid hashes and effective search paths. No reference
operation downloads a grid or uses an unrecorded user cache. A missing grid is
missing oracle infrastructure, not evidence of unsupported product behavior.

Use separate reference and product processes when their native stacks cannot
safely coexist. Existing Rasterio benchmark helpers already demonstrate that
process boundary; their timings are not qualification evidence. Exchange arrays
using an existing lossless serialization, such as NumPy arrays with pickling
disabled, and typed JSON observations. Preserve shape, dtype, missing values,
nonfinite classes and error/warning identity. The GDAL Python oracle may use a
separate interpreter; record its own NumPy/Python and loaded-library identities.

## Semantic owners and comparison rules

Each assertion cites its owning contract. Qualification consumes those rules;
it supplies no second window, mask, conversion, sampling or exception engine.

| Concern | Owner and comparison |
| --- | --- |
| Band order/repetitions, HW/CHW/NCHW, output identity, storage, allocation and streams | [Array contract](array-contract.md); exact shape, rank, dtype and identity assertions |
| Window values, clipping, sizes, conflicts and boundless geometry | [Window contract](window-contract.md); exact discrete results and declared coordinate bounds |
| Public resampling names/IDs and operation admission | [Resampling contract](resampling-contract.md); exact values and error classification |
| Affine objects and coefficient order | [Affine contract](affine-contract.md); copied coefficients exact; its small computed examples use relative and absolute tolerance `1e-12` |
| Metadata, profiles and CRS values | [Metadata contract](dataset-metadata-contract.md), [CRS contract](crs-contract.md) and [writer contract](raster-writing.md); exact copied facts, presence and containers; CRS semantic equivalence follows its owner |
| Masks, flags, nodata and masked-return differences | [Dataset mask contract](dataset-mask-contract.md); exact mask bytes, flags and validity, independently of pixels |
| Sampling, rounding, status and validity | [Pixel contract](pixel-contract.md); copied samples, integer results, masks and statuses exact; computed floats use a case's independently justified bound |
| Native failures, lifetime and completion | [API contract](api-contract.md); typed codes, owner retention and completion obligations |

Compare complete logical outputs, including repeated bands, before summaries.
Integer and copied-value equality cannot be weakened by a general `allclose`.
For computed floats, record numeric `atol`, `rtol`, units, finite domain and
the owning rule or independent error derivation. Require
`abs(actual-reference) <= atol + rtol*abs(reference)` on finite values;
compare NaN locations and infinity signs separately. A copied floating sample
stays exact; bit-preserving operations also preserve its bits. No blanket
epsilon applies to pixel values, CRS units and affine coefficients together.
An absent numerical bound prevents a tolerant compatibility claim.

Point bilinear sampling does not establish general GDAL RasterIO reduction
filter parity. Exact-floor boundaries, ties-to-even integer rounding and the
shared sampler's any-band invalidity follow their owners. A bounded convention
difference has its own expectation; a tolerance must not hide a different
pixel, mask, integer rounding bin or error. A reference defect requires an
independent expected answer and the owning contract's documented divergence.

Public-API adapters invoke the ordinary APIs and observe their results before
serialization. They must not squeeze singleton axes, reshape, cast, fill,
calibrate, reorder or reconstruct a result to make it compare. Type observations
precede value serialization: equal strings do not erase an enum/string mismatch.
cuGeo-owned classes use their contract's type requirements rather than requiring
Rasterio class identity. Declared request translations belong to
`intentional_difference` rows and retain both original calls. A native exception
must not be rewritten into the expected Python exception by the test adapter.

## Manifest and dispositions

One finite manifest supplies case identity and expected coverage to the existing
Python tests, fixture verifiers and host/device runners. Minimal shared manifest
and result validation is sufficient; qualification adds no scheduler, benchmark
framework or runtime fallback. Unknown fields, enum values and schema revisions
are errors. The manifest and results are machine-readable JSON records.

| Manifest field | Required meaning |
| --- | --- |
| `schema`, `reference` | Recognized schema revision and immutable environment-lock identity/hash |
| `cases[].id`, `workflow`, `stage` | Unique stable case ID and its bounded workflow stage |
| `owner` | One primary semantic owner, as repository path and heading |
| `calls` | Product/reference public symbols, exact arguments, selected image/grid, band selection, dtype, output shape/storage/residency and method |
| `fixtures`, `oracle` | Existing manifest/case IDs, relative paths and hashes, generator/recipe identity, oracle artifact hashes or live reference command/driver |
| `disposition`, `reason` | Exactly `compatible`, `intentional_difference` or `unsupported`, with a bounded input predicate and owner-backed reason |
| `tier`, `required`, `capabilities` | `merge` or `on-demand`, requiredness for that selection, actual features and hardware needed |
| `assertions` | Unique assertion IDs, semantic owner, observable field, independent expected source and exact/tolerant rule; error/warning expectations include stage and typed identity/code |

A compatible case must match the declared reference observations. An intentional
difference checks both reference observations and the independently specified
cuGeo result, then checks the precise difference predicate. It cannot swallow an
unrelated mismatch. An unsupported case records the missing capability and,
where callable, asserts its exact refusal class and code. Each required gap
assertion must pass: a changed refusal or newly successful capability fails the
fixed expectation and requires updating the manifest's disposition and coverage.
Gap checks contribute zero reference comparisons and cannot qualify pixels.
Invalid input rejected by both engines is an error-comparison case, separate
from a capability gap. No broad expected-failure pattern admits either class.
Disposition is fixed before execution; a failing compatible case cannot relabel
itself unsupported. Contract requirements whose APIs are absent remain explicit
gaps rather than tests that pass because a method is missing.

## Bounded workflows

Select representative dimensions and modes, not an unbounded Cartesian product.
The initial host selection uses supplied NumPy output and the delivered API.
Workflows that write combine read, computation where applicable, write and
independent reopen. An `intentional_difference` stage does not certify another stage's
Python compatibility; stage records retain their separate dispositions.

| Workflow | Executable boundary and evidence |
| --- | --- |
| Selected window to written image | Portable UInt16/C3 TIFF, in-bounds integer `Window(2,1,7,5)`, scalar `1`, singleton `[1]`, ordered/repeated `[3,1,3]` and all bands. Compare every selected sample, rank, dtype and unchanged metadata. Write an admitted complete gray/RGB image with an explicit `RasterWriteProfile`; reopen with Rasterio and GDAL and compare pixels and stored fields. Typed-profile construction has disposition `intentional_difference`; it establishes no profile-dictionary compatibility. |
| Caller output and nearest resize | Read the same fixture into exact HW/CHW NumPy outputs with padding/positive spatial steps; preserve object identity and untouched backing. Include one nonempty nearest resize and mismatched rank/channel/dtype arguments. Record current versus required `out`/`out_shape` behavior explicitly; exercise the owner's conflict rule only when delivered. |
| Single-band read, affine compute and reopen | Reuse compact single-band TIFF fixtures and the deterministic distinct-band/axis inputs in the array tests. Preserve `(1,H,W)` versus scalar `(H,W)`, including one-row/one-column inputs. Read, perform identity or independently modelled affine sampling, write a complete image and compare independent reopened pixels and grid. Computation and typed writer spellings have disposition `intentional_difference`. |
| Metadata/profile copy, conversion and separate masks | Full ordinary profile-dictionary copy/modify/write/reopen, `out_dtype` precedence/conversion and separate mask reads are outside the initial host selection. Reference-only probes establish no delivered workflow. Qualification consumes the metadata and mask owners above and the [array contract](array-contract.md#read-dtype-conversion) for conversion admission and numeric rules. Host conversion has separate generated fixtures and public API checks; it remains outside this initial workflow selection. No adapter substitutes `astype`, derives masks from product pixels or drops profile fields. |
| Reprojection and RPC | Focused explicit-grid native/host tests do not qualify Rasterio-shaped warp calls, implicit/default output grids or RPC Python compatibility. These workflows are outside the initial host selection. This contract defines no warp namespace, grid-planning or RPC semantics. Future cases require an actual repository semantic owner for admitted calls, models, heights, CRS, nodata and numerical rules before admission. No default-grid or zero-height surrogate is a qualification case. |

Every future matrix case requires a repository semantic owner before admission;
a proposed feature supplies no executable requirement. Reuse existing
fixtures only within that owner's admitted domain.

Reuse `tests/data/portable_tiff/SOURCE_MANIFEST.json`, compact TIFFs in
`tests/data/f1/SOURCE_MANIFEST.json`, `tests/data/bilinear_edges.json` and existing
array/affine fixtures and generators. The [fixture manifest guide](../tests/data/FIXTURE_MANIFEST.md)
owns provenance. Its generator owns any changed fixture or oracle. Small
deterministic inputs may reuse existing independent test models, with recorded
recipe, seed and input hashes. Persisted mask provenance is a separate corpus
gap; do not manufacture a second source-mask corpus here.

## Tiers and result accounting

The merge selection requires a small host workflow set, real reference calls,
fixture integrity and manifest/result validation through existing host runners.
Default and feature-enabled builds retain distinct identities. A host feature
phase is required only for rows explicitly selected for it; a default build
cannot prove enabled reprojection behavior by skipping it. The current host
runner has no shared manifest/result accounting, and its default Python phase
does not execute all feature-enabled host cases.

GPU rows run on demand under the repository's GPU admission rules. Compare their
complete pixels with independently generated reference values after the declared
completion boundary. Separately assert current/explicit stream ordering,
residency, supplied-output identity, owner retention and safe failure draining
under the array/API contracts. Rasterio need not accept CuPy arrays. Copying
completed device results to the host for comparison is test activity; it proves
no runtime residency claim. Hardware, native features, SDKs and driver identities
accompany device evidence. Existing device tests and observers remain their
owners; pixel equality alone cannot prove stream ordering.

Each result contains `schema`, `source_commit`, product DSO/package hashes and
features, reference-lock hash and observed identities, manifest hash, selected
tier/case IDs, command, exit status and artifact paths/hashes. Each case contains
its disposition, `pass`/`fail`/`skipped`/`incomplete` execution outcome, reason,
executed assertion IDs and per-assertion expected/actual observations, independent
oracle identity, rule, compared logical-element count and mismatch diagnostics.
Record compatible comparisons, intentional-difference checks, unsupported checks
and skips separately. Derive totals from records; do not trust reported totals.

Validation derives the required case/assertion set from the selected manifest.
Every required assertion must execute exactly once and pass, including callable
unsupported-case refusal and capability assertions; duplicates, extra IDs and
missing records fail. An error case must compare
the declared typed failures; it cannot count a successful pixel comparison.
Every required nonempty value assertion must compare its complete expected
element domain. The selection must include at least one successful nonempty
compatible pixel comparison and its exact shape/type checks. Zero comparisons,
error-only execution or an all-unsupported selection cannot qualify a workflow.
Empty-result cases compare their required shape/type/metadata without inflating
pixel totals. A difference check never increases compatible-case totals.

Missing required fixtures, oracle artifacts, drivers, grids or reference
installation; hash/version drift; failed reference execution; unrecognized
output; and required skips fail qualification. Optional unavailable hardware
reports `skipped`/`incomplete`, with the reason, and supports no device claim.
An infrastructure failure is never an unsupported product disposition. A report
names the finite rows it qualifies and discloses omitted tiers and gaps.

## Negative controls

Qualification validation must fail on a changed expected pixel, rank, dtype or
exception mapping, a wrong refusal class/code or a newly successful capability
in a fixed gap case; a missing/duplicate required case or assertion; and an omitted
workflow stage. Independently remove a required fixture and oracle, supply a
different reference version or database hash, and provide zero comparisons or
only unsupported records. Each must fail before producing a qualification pass.
For an optional GPU selection, removing hardware must produce a disclosed skip
without device evidence. These are executable guard tests, not tests of prose.

## Read conversion evidence

The Python reference is source-built Rasterio 1.4.4 with GDAL 3.8.4 and NumPy
2.2.6. Runtime qualification additionally requires the complete environment
identity defined above; the [design probe](../scripts/probe_dtype_conversion.py)
checks versions but does not perform that environment admission.
The source-only probe verifies numeric pairs against an independent rational/
IEEE model, output precedence, scalar/singleton/repeated selections, positive
strides, source metadata, no implicit calibration and conversion ordering.
It records reference defects separately. Its `--negative-control {wrapping,precedence,order}` option deliberately
corrupts expectations and must fail.
Probe execution establishes no cuGeo runtime or CUDA qualification.

Implementation fixtures require all type pairs, saturation limits, adjacent
half-integers, signedness, nonfinite values, signed zero, Float32 precision
boundaries and subnormals. Merge-tier host API checks combine conversion with
selection, padding/positive strides, output identity, out-shape conflicts,
admitted resampling, explicit selected overviews, nodata collisions and fill.
Each admitted CUDA route runs the same independent values on demand and
checks residency, producer/current/explicit-stream ordering, early release,
reader closure, budget refusal and failure draining. Missing runtimes or
oracles are skipped/incomplete, never a conversion pass.

Host conversion fixtures in `tests/data/read_conversion` retain each GDAL
observation alongside the exact rational/IEEE model result. Their environment
record pins source and dependency artifacts, the compiler/build evidence,
Python ABI, loaded native libraries, extensions and private PROJ data. The
fixture generator verifies that evidence and the effective private PROJ path
before recording values. The older version-only design environment supplies
no historical build-provenance claim.

The permitted Float32 NaN-to-Int16 defect is exactly observed -32768 versus
model zero. Small and vector-sized reads retain both observations. Finite
Int16 mismatches, a different NaN result and a different source/destination
pair remain errors unless the existing exact half-unit proof applies. The
Float32-to-Int32 NaN exception retains its own minimum-Int32 guard. Bounded
wrapper fills and uniform source fills are recorded separately from numeric
conversion defects; their expectations follow the array contract's direct
destination-fill rule.
