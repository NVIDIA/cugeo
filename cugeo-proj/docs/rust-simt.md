<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust SIMT experiment

The isolated `experiments/rust-simt` crate implements cugeo-proj operations as
CUDA Oxide kernels written in Rust. It is not part of the default build or
package, and no cugeo-proj API selects it. Every kernel is experimental and
unqualified. The registry lists no implementation of it.

## Implementations

The crate builds one PTX module. Each implementation identifier below names the
operations that one kernel family covers; the benchmark adapter reports it in
its response.

| Implementation | Operations |
| --- | --- |
| `rust-simt-karney6-v1` | Karney order-6 UTM forward, written independently of the CUDA C kernels |
| `rust-simt-poder-engsager6-v2` | UTM forward and inverse with the Poder/Engsager order-6 Clenshaw formulation of the CUDA C kernels |
| `rust-simt-cylindrical-fp64-v1` | Web Mercator, Mercator variants A and B, and Equidistant Cylindrical |
| `rust-simt-tmerc-general-fp64-v1` | The three registered general Transverse Mercator profiles |
| `rust-simt-conformal-fp64-v1` | Lambert Conformal Conic and Polar Stereographic |
| `rust-simt-azimuthal-fp64-v1` | Spherical Orthographic, Gnomonic, and Azimuthal Equidistant |
| `rust-simt-sinu-robin-fp64-v1` | Sinusoidal and Robinson |
| `rust-simt-equal-area-fp64-v1` | Albers, Cylindrical Equal Area, and Lambert Azimuthal Equal Area |
| `rust-simt-world-fp64-v1` | Equal Earth, Mollweide, Eckert IV, Eckert VI, and Natural Earth |
| `rust-simt-specialized-fp64-v1` | Hotine Oblique Mercator, Krovak, and Geostationary Satellite View |
| `rust-simt-repair-fp64-v1` | Oblique Stereographic and Winkel Tripel |
| `rust-simt-geocentric-fp64-v1` | The four registered WGS 84 geocentric profiles |
| `rust-simt-helmert-fp64-v1` | The four registered static and dynamic Helmert profiles |
| `rust-simt-frame-composition-fp64-v1` | The registered Qatar projection, datum transformation, and UTM zone 39N projection in one kernel |

Each operation is a `#[device]` function that a bulk kernel calls, so the
crate also shows caller-kernel composition inside one device module. The
Clenshaw artifact has a compatibility kernel that consumes a private by-value
lowering of `cugeo_proj_transform_io`. It covers strided AoS buffers, exact
in-place execution, sliced validity, row statuses, and a caller-selected
stream.

The UTM kernels call libdevice `__nv_sincos` and `__nv_rsqrt` directly, because
CUDA Oxide lowers Rust `sin_cos()` to separate `__nv_sin` and `__nv_cos` calls.

## Toolchain

The crate pins cuda-oxide commit
`6abfaa091e29a6275c1943895bfbc97efa306e98`, Rust nightly 2026-08-28,
cuda-core 0.3.1, and libm 0.2.15. The
[experiment README](../experiments/rust-simt/README.md) gives the build,
run, sanitizer, and resource-inspection commands. The PTX targets `sm_89`;
CUDA 12, `sm_75`, and other GPUs are untested.

The [benchmark adapter](rust-simt-adapter.md) runs any of these kernels on
external fp64 coordinate files for one fixed schedule.
