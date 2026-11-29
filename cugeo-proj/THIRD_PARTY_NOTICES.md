<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Third-party notices

The declarations guarded by `ARROW_C_DATA_INTERFACE` and
`ARROW_C_DEVICE_DATA_INTERFACE` in `include/cugeo/proj/arrow.h` are adapted from
Apache Arrow, copyright The Apache Software Foundation, under the Apache
License 2.0. The complete license is distributed as `LICENSE`.

The Poder/Engsager Transverse Mercator implementation is based on NVIDIA
RAPIDS cuProj and PROJ work. Copyright 2023 NVIDIA CORPORATION. The NVIDIA
material is licensed under Apache-2.0.

The UTM convergence derivative and factor-domain guards in `src/convergence.rs`
and `kernels/cuda/utm.cu` are adapted from PROJ's `factors.cpp` and `deriv.cpp`.
They use the same MIT license below.

The inverse geocentric conversion in `kernels/cuda/operations/geocentric/rows.cuh`
and the polar height and normalization facts in `src/ffi/geocentric.rs` are
adapted from the geodetic routine of PROJ's `cart.cpp`. The forward preparation
and `adjlon` in `src/resolution/route.rs` and the stack steps in
`src/resolution/host.rs` are adapted from `fwd_prepare` and `fwd_finalize` of
PROJ's `fwd.cpp` and from `adjlon.cpp`. They use the same MIT license below.

Projection formulas and coefficient tables are based in part on PROJ. PROJ's
`COPYING` identifies Frank Warmerdam as the nominal copyright holder for the
initial PROJ 4.3 code and Gerald Evenden as its principal author. The MIT
license notice for the applicable PROJ material follows:

> Copyright (c) 2000, Frank Warmerdam
> Copyright (c) 2016, Thomas Knudsen / SDFE
> Copyright (c) 2018, Thomas Knudsen / SDFE
>
> Permission is hereby granted, free of charge, to any person obtaining a
> copy of this software and associated documentation files (the "Software"),
> to deal in the Software without restriction, including without limitation
> the rights to use, copy, modify, merge, publish, distribute, sublicense,
> and/or sell copies of the Software, and to permit persons to whom the
> Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included
> in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
> DEALINGS IN THE SOFTWARE.
