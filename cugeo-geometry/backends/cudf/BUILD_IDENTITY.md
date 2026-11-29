<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-geometry-cudf build identity

This file is normative for build-identity serialization. It is part of the source
closure it governs. The exact ordered property arrays and two complete format
vectors are checked in at `tests/identity-fixtures.json`; the deterministic
generator is `../../tools/generate_cugeo_geometry_cudf_identity_fixtures.py`.

Each component hashes this ASCII byte stream exactly:

```text
spatial-cudf/build-component\n
kind=<base-10 u32>\n
name=<fixed ASCII name>\n
version=<lowercase hex of exact UTF-8 version bytes>\n
property-count=<base-10 u32>\n
<key>=<lowercase hex of exact UTF-8 value bytes>\n
...
```

There is no binary integer or host-endian field. Counts have no leading zero.
Booleans are `ON` or `OFF`. Missing/inapplicable values are `unavailable`. Empty
values encode as an empty string after `=`. Real paths are normalized absolute
paths without a trailing slash. SHA-256 values are 64 lowercase ASCII hexadecimal
bytes before the value-wide hexadecimal encoding. CMake lists and flags use their
exact generated UTF-8 strings, including spaces and semicolons.

The ten kinds, fixed names, and property counts are:

| Kind | Name | Count |
| ---: | --- | ---: |
| 1 | `libcudf` | 6 |
| 2 | `rmm` | 6 |
| 3 | `cccl` | 4 |
| 4 | `cuda-runtime` | 6 |
| 5 | `cuda-toolkit` | 5 |
| 6 | `cugeo-geometry-cuda` | 6 |
| 7 | `compiler-abi` | 39 |
| 8 | `architecture` | 23 |
| 9 | `patch-manifest` | `2 + 3N`, where N is the validated patch count |
| 10 | `source-closure` | 9 |

The literal keys and their order are the `properties[].key` arrays in either
fixture. The native fixture additionally demonstrates the repeated
`patch.<i>.order`, `patch.<i>.id`, `patch.<i>.sha256` triples. Production values
come from the sources listed in [Value sources](#value-sources); changing a key,
order, value normalization, or source is a format change. A normalization or
value-source change must change the hashed schema definition in CMake, native
code and the fixture generator together. For a same-key change, include the
changed rule in the definition's hash material: implementation and Value sources
prose alone do not change the schema identity. Regenerate the Rust pins and
fixtures and verify their byte streams independently. The fixture verifier and
native identity tests check agreement of the emitted definitions and streams.

For kinds 7–10, `version` contains the lowercase SHA-256 of the component's
canonical schema definition. Kinds 1–6 retain their resolved dependency releases.
The schema definition is an ASCII stream:

```text
spatial-cudf/build-component-schema\n
encoding=ascii-lf;counts=canonical-decimal-u32;values=utf8-lowerhex\n
kind=<kind>\n
name=<name>\n
property=<key>\n
...
```

Keys occur in the component's declared order. The patch schema lists
`candidate_manifest.sha256`, `patch.count`, `patch.<i>.order`, `patch.<i>.id`
and `patch.<i>.sha256`; the indexed triple repeats for each applied patch.
Native validation rejects a missing, unknown or mismatched schema identity
before accepting a component sequence or computing its complete identity.
The source-closure schema appends the exact source-tree input rule after its
property lines:

```text
source.tree=backends/cudf,backends/cudf-interop,common/metadata,backends/velox/tools/prepare-velox.py,tools/native/prebuilt_package_manifest.py,backends/cuda/cmake/CudaArchitectures.cmake,crates/plan/src/*.rs,crates/plan/examples/semantic_identities/*.rs,crates/plan/examples/semantic_identities.rs,crates/plan/Cargo.toml,Cargo.toml,Cargo.lock,rust-toolchain.toml\n
```

The complete identity hashes this ASCII stream exactly:

```text
spatial-cudf/complete-backend\n
abi=2\n
component-count=10\n
component=<kind>:<name>:<version-hex>:<component-digest-hex>\n
...
```

Components occur once in numeric order. `version-hex` is lowercase hexadecimal of
the exact UTF-8 bytes exposed in `cugeo_geometry_cudf_build_component.version`.
`component-digest-hex` is the 64-byte lowercase ASCII representation of the raw
component SHA-256 value exposed by the C API.

The canonical generator writes the fixture-file and complete-stream digests to
[`tests/identity-fixture-pins.json`](tests/identity-fixture-pins.json), the native
test vectors to `tests/identity-fixture-pins.hpp`, and the Rust schema constants.
Regeneration must be byte-identical, and tests must hash every embedded component
and complete stream independently before accepting these values.

## Value sources

`cmake/GenerateBuildIdentity.cmake` emits the components and writes the
identity files. `cmake/SourceClosureIdentity.cmake`,
`cmake/ToolchainFingerprint.cmake`, `cmake/DependencyIdentity.cmake`,
`cmake/SdkIdentity.cmake` and `cmake/IdentityInputs.cmake` compute the values,
over the candidate `cmake/NativeCandidate.cmake` selects; `CMakeLists.txt`
computes the header and contract digests. The roots below are the
candidate install root, the runtime/transitive install root, and the
cugeo-geometry-cuda SDK root named by the Phase 0 candidate manifest
(`CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST`); `CUGEO_GEOMETRY_CUDA_PREFIX` may select the
SDK root.

- Versions. Kinds 1-6 carry the resolved dependency version. In
  descriptor-validation builds, which have no native dependencies, they are
  `unavailable`, as are the dependency-derived property values (tree counts
  are `0`). In those builds `patch-manifest`'s `candidate_manifest.sha256` is
  the SHA-256 of the fixed string
  `spatial-cudf/descriptor-validation/no-candidate`, not of a manifest file.
- `libcudf`, `rmm`. `library.*` is the real path and SHA-256 of the imported
  `cudf::cudf` or `rmm::rmm` library. `cmake.*` is the tree of `cudf_DIR` or
  `rmm_DIR`. `include.*` is the tree of `<candidate root>/include/cudf` for
  libcudf. For RMM it is the files under `rmm`, `nvtx3` and `rapids_logger` in
  `<runtime root>/include`, named relative to that directory; RMM's and
  libcudf's public headers include all three.
- `cccl`. `cmake.*` is the tree of `CCCL_DIR`; `include.*` is the tree of
  `<runtime root>/include/rapids`.
- `cuda-runtime`. Real path, ELF SONAME and SHA-256 of the imported `CUDA::cudart`
  and `CUDA::cuda_driver` libraries.
- `cuda-toolkit`. `root.realpath` is the runtime root. `nvcc.*` is the real path
  and SHA-256 of `CMAKE_CUDA_COMPILER`. `include.*` is the tree of
  `<runtime root>/targets/<target>/include`, where `<target>` is
  `x86_64-linux` on an x86-64 host and `sbsa-linux` on an aarch64 host.
- `cugeo-geometry-cuda`. Real path, SONAME and SHA-256 of the imported
  `cugeo::geometry_cuda` library; SHA-256 of
  `<SDK root>/include/cugeo/geometry/cuda/api.h`; the tree of `<SDK root>/include`.
- `compiler-abi`. CMake's compiler identities and versions, plus the real path
  and SHA-256 of each compiler, the CUDA host compiler, linker, `ar`, `ranlib`,
  each compiler launcher, `cmake`, and the toolchain file, and the three
  `CMAKE_SYSROOT*` values.
- `architecture`. CMake system, processor, generator and build type; the
  effective flags (base flags plus the build type's flags); the C++ standard,
  extensions and hidden-visibility settings, which are the constants `20`, `OFF`
  and `ON`; `CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES` (an explicit override, otherwise
  the portable target list for native builds or an empty string for
  descriptor-validation builds); the
  `CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY`, `CUGEO_GEOMETRY_CUDF_BUILD_PROBES` and
  `CUGEO_GEOMETRY_CUDF_BUILD_TESTS` options; whether strict temporary routing is
  enabled (the manifest carries every strict-routing patch); and the
  `CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ` option (`option.with_cugeo_proj`; default
  `ON`, and `OFF` in the descriptor-validation build), which decides whether
  ST_Transform executes, with the cugeo-proj package it links: `cugeo_proj.version` is the
  resolved `cugeo_proj` package version, `cugeo_proj.library.*` the real path,
  SONAME and SHA-256 of the imported `cugeo::proj` library, and
  `cugeo_proj.include.*` the tree of its first interface include directory.
  Without the option every `cugeo_proj.*` value is `unavailable` and the count
  `0`.
- `patch-manifest`. SHA-256 of the dependency-identity manifest, then the applied
  patches in manifest order (order is the one-based index). A Velox named patch
  has no Phase-0 ID: its ID value is `unavailable`, its SHA-256 is the patch's
  digest, and the dependency-identity manifest binds its name and base provenance.
- `source-closure`. SHA-256 of `include/cugeo/geometry/cudf/api.h`,
  `include/cugeo/geometry/cudf/arrow_c_abi.h`, `cmake/VerifyNativeDependencies.cmake`,
  `../../tools/native/source_inventory.py`,
  `../velox/tools/prepare-velox.py` and the installed SDK's
  `share/cugeo-geometry-cuda/contracts/capabilities.json` and the nanoarrow source
  archive that `dependencies/source-archives.lock` pins (both `unavailable` in
  descriptor-validation builds), then the source tree.

Every `*.tree_sha256` value hashes this ASCII stream:

```text
spatial-cudf/file-tree\n
file-count=<base-10 count>\n
file=<lowercase hex of the root-relative path>:<file SHA-256>\n
...
```

Files are every regular file under the root, sorted by path. Symlinks are
rejected. A missing root has count `0` and digest `unavailable`. The source tree
covers every regular file the `source.tree=` rule above names, with paths
relative to `backends/cudf`. It
excludes `__pycache__`, `*.pyc`, `*.pyo` and version-control directories.

Source identity is rebuild-aware. The hashed files above (manifests, imported
libraries, verifier scripts, the capability contract, compilers, `nvcc`, host
tools, launchers, the toolchain file, `api.h` and every file of a hashed tree)
are CMake configure dependencies, so changing one regenerates the identity. The
`cmake` executable is hashed but is not a configure dependency; replacing it in
place does not trigger regeneration. The `cugeo_geometry_cudf_verify_source_identity`
target recomputes the source tree before the libraries build and fails if it
changed without regeneration. At first use, native code recomputes the complete
digest from its compiled component table and fails if it differs from the
configured value.
