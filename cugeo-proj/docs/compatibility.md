<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Compatibility matrix

cugeo-proj uses SemVer at version `0.1.0`. APIs and the C ABI remain provisional
through 0.x. `VERSION`, Cargo package metadata, Python metadata, and runtime
diagnostics are checked for equality.

The build lanes are:

| Lane | Build |
| --- | --- |
| CPU | Ubuntu 24.04 x86-64, glibc 2.39, GCC 13.3, Rust 1.85.1, PROJ 9.4; Python 3.11 and 3.14 |
| C++ wrapper | C++20, GCC 13.3 and Clang 18 |
| C++ device experiment | C++20 and CUDA C++20, CUDA toolkit 13.1, `sm_89` |
| CUDA 12 | Ubuntu 24.04 x86-64, CUDA toolkit 12.9, default `sm_75`, `sm_89`, `sm_90`, and `sm_100` SASS plus `compute_75` PTX |
| CUDA 13 | Ubuntu 24.04 x86-64, CUDA toolkit 13.1, default `sm_75`, `sm_89`, `sm_90`, and `sm_100` SASS plus `compute_75` PTX, driver 580+ |
| Python arrays | NumPy 2; optional CuPy 14.0.1+ |
| Arrow Device | Apache Arrow C Device ABI; optional PyArrow 22+ |

The GPU tests have run only with CUDA 13 on `sm_89`. The CUDA 12 lane, the
other SASS targets and the PTX fallback are untested.

The default build needs no CUDA toolkit and loads PROJ dynamically. A CUDA build
needs the toolkit only while compiling the CUDA C artifact. The Rust SIMT
experiment's cuda-oxide compiler and nightly toolchain stay out of the default
packages. Missing libraries,
missing/old drivers, no current context, mismatched contexts, and unsupported
compute targets produce explicit diagnostics.

CUDA preparation requires PROJ 9.8 or newer for the ellipsoidal EQC, CEA, and
LAEA profiles whose selected-operation semantics changed across PROJ versions.
Host execution remains available on the general PROJ 9.4 compatibility floor.
The registry records the requirement on each affected profile.

Fixed WGS84 UTM CUDA preparation and experimental descriptor export resolve
arithmetic from the loaded PROJ runtime. A runtime that matches no unique
implemented norm/contraction model returns `UNSUPPORTED`. This is an unresolved
CUDA capability gap; it does not narrow the supported-runtime or one-micrometre
contract. Host plan creation and host/NumPy transforms use PROJ directly and
remain available without that CUDA arithmetic match. Convergence evaluation
and UTM frame planning also require the arithmetic fact and report its failure
as a call-level error. Transient PROJ initialization failures are retryable;
definitive classification outcomes are cached.

For expected-success rows, cugeo-proj's numerical contract permits at most
one micrometre of horizontal error against the runtime PROJ operation, except
fixed WGS84 UTM forward rows whose PROJ northing exceeds `1e8` metres (see
[coordinate acceptance](operations.md#coordinate-acceptance-and-numerical-agreement)).
It does not require bit-exact coordinates. The
[coordinate-acceptance contract](operations.md#coordinate-acceptance-and-numerical-agreement)
also requires matching the selected PROJ algorithm's acceptance and failures.
Host and CUDA execution apply registered bounds that are narrower than PROJ's
for some profiles, reporting `OUT_OF_DOMAIN` with cause
`OUTSIDE_IMPLEMENTATION_LIMITS` for rows PROJ can transform.
These exclusions are implementation capability gaps against the contract.
See [Errors and per-point statuses](guide/reference/errors-and-per-point-statuses.md) for the
affected profiles.

PROJ arithmetic can change between releases. For example, three-dimensional
route heights differ by about 1e-9 m between PROJ 9.4 and PROJ 9.8. Device and
host results can therefore differ at that scale.

The platform targets align with the RAPIDS 26.08 environment. The default SASS
list is `sm_75`, `sm_89`, `sm_90`, and `sm_100`. CUDA 12.8 introduced `sm_100`.
The Cargo and OpenUSD builds omit default targets that the detected toolkit
cannot compile, so CUDA 11.8 through 12.7 omit `sm_100` with a visible
diagnostic. `CUGEO_PROJ_CUDA_ARCHS` replaces the ordered SASS list. An explicit
selection that includes a known unsupported target fails before compilation.
The OpenUSD `CMAKE_CUDA_ARCHITECTURES` override uses the same known-target
validation and normalizes to real SASS plus PTX for its first selected target.
The build emits `compute_75` PTX for the default list. With an override, it
emits PTX for the first selected architecture. The commands in
`CONTRIBUTING.md` describe local checks.

## Projection compatibility

The [generated capability reference](capabilities.md) lists projection,
Helmert, geocentric and frame profiles. Their directions, domains and
qualification states are recorded in the canonical `registry/operations.json`.
[Supported operations](operations.md) explains how a selected operation
matches the registry.

The default CUDA implementations are marked `implemented-unqualified` in
0.1.0. This qualification status makes no release claim for any GPU, driver,
toolkit or compiled artifact. It does not relax the one-micrometre numerical
requirement.

The registry also records intentionally unsupported profiles and their
reasons. They do not fall back to a nearby profile or a ballpark operation.
