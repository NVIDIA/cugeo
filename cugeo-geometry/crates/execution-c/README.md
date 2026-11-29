<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-execution-c

`cugeo-geometry-execution-c` is the C library a host engine links to compile a spatial
fragment before it runs one. The engine describes its input columns with stable
field IDs and types, names a point-region join or a row-preserving scalar call,
and gets back an owned handle with the recipe its operators execute. The
library binds the request with cuGeo's shared binder and selects it with
`cugeo-geometry-execution`; it reads no data and touches no device.

| Header | Declares |
| --- | --- |
| `include/cugeo/geometry/fragment.h` | Field declarations and the point-region join: `cugeo_geometry_fragment_{compile,recipe,projection,release}` |
| `include/cugeo/geometry/function.h` | Scalar calls (Area, Centroid, Distance, XMin, NPoints, DWithin): `cugeo_geometry_function_{compile,recipe,release}` |

Every compile, recipe and projection call returns a
`CUGEO_GEOMETRY_FRAGMENT_*` status; release returns nothing. A refused compile
returns its refusal class, `UNSUPPORTED_MEANING`, `MISSING_CAPABILITY` or
`RESOURCE_LIMIT`, publishes no handle and fills the optional
`CuGeoGeometryFragmentDiagnostic` with the deciding layer (request validation,
binder or Select), a subject and a reason.
`INVALID_ARGUMENT` is ABI misuse, such as a NULL pointer, a wrong
`struct_size` or an undefined enumerator; `INTERNAL` is a caught panic. Decide
on the status and layer, not on the text. A refused request may be followed by
another compile, and each handle is released exactly once. The ABI is internal:
requests carry `struct_size` and no version, and both headers change with the
Rust structs in `src/`.

## Build and link

Cargo builds the static library `libcugeo_geometry_execution_c.a`. The build script
generates the layout test, its probe and pins from the headers with
[`tools/abi_mirrors.py`](../../tools/abi_mirrors.py), and cugeo-geometry-execution's
build script generates its C ABI mirror, so the build needs uv, Python 3.12 or
newer, libclang (`LIBCLANG_PATH` selects one) and CMake; none of them is a
runtime dependency of the library:

```bash
cargo build --locked -p cugeo-geometry-execution-c
```

A CMake engine adds the crate directory and links `cugeo::geometry_execution_c`.
The target carries the headers through `cugeo::geometry_execution_c_headers` and
the native libraries the archive needs (`gcc_s`, `util`, `rt`, `pthread`, `m`,
`dl`):

```cmake
add_subdirectory(<repo>/crates/execution-c cugeo-geometry-execution-c)
target_link_libraries(my_engine PRIVATE cugeo::geometry_execution_c)
```

The CMake build runs `cargo build --locked` into the build tree on every build
and leaves to Cargo whether anything changed, so a header or table edit reaches
the archive; it needs `cargo` and the build prerequisites above on `PATH`.
Release, RelWithDebInfo and MinSizeRel build Cargo's `release` profile; other configurations build `dev`. Set
`CUGEO_GEOMETRY_EXECUTION_C_CARGO_JOBS` to limit cargo's parallel jobs.
`backends/velox/CMakeLists.txt` consumes it this way.

A component that needs only the declarations, not the library, includes
`cmake/headers.cmake` and links the INTERFACE target
`cugeo::geometry_execution_c_headers`. It needs no cargo and links no Rust:

```cmake
include(<repo>/crates/execution-c/cmake/headers.cmake)
target_link_libraries(my_component PRIVATE cugeo::geometry_execution_c_headers)
```

## Check

```bash
cargo test --locked -p cugeo-geometry-execution-c
```

`tests/abi.rs` compares compiled fragments with the canonical plans the SQL
frontend produces for the same query, reports each status with its layer, and
checks that a refused request publishes no handle and that a later request
succeeds. `tests/layout.rs` compiles a layout probe as C11 and as
C++17 and compares every struct's size and alignment, every field's offset and
size and the status and layer codes with the Rust items, and compiles a pin
source that holds the same numbers with `_Static_assert`; it needs
`cc` and `c++` (or `$CC` and `$CXX`). The crate's build script writes the
test body, the probe and the pins from the headers with `tools/abi_mirrors.py`. `tests/dependencies.rs` checks that the resolved dependency graph holds
no CUDA runtime, SQL frontend or async I/O package, that every shipped header
includes only `cugeo/` siblings and standard library headers: C17 headers in
every header, and C++17 headers too in `.hpp`-style C++ headers, that Rust sources pull in no
file from outside the crate except their build script's `OUT_DIR` outputs and,
in `build.rs`, the shared build helper `tools/abi_build.rs`, and that every
source stays within 1500 lines.

`tests/c-consumer` is a C-only CMake project. By default it links only the
header target, with no cargo on `PATH`; with `-DCONSUMER_LINK_LIBRARY=ON` it
links the library and compiles a fragment:

```bash
env PATH=/usr/bin:/bin .venv/bin/cmake -S crates/execution-c/tests/c-consumer -B build/c-consumer-headers
env PATH=/usr/bin:/bin .venv/bin/cmake --build build/c-consumer-headers
build/c-consumer-headers/consumer
.venv/bin/cmake -S crates/execution-c/tests/c-consumer -B build/c-consumer \
  -DCONSUMER_LINK_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
.venv/bin/cmake --build build/c-consumer && build/c-consumer/consumer
```
