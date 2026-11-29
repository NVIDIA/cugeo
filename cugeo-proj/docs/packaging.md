<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python packaging

cugeo-proj is distributed as source. There is no package-index release. The
source tree builds one platform wheel, `cugeo-proj`, with CUDA-major extras.

## Extras and native payloads

`cu12` adds `cupy-cuda12x` and `cu13` adds `cupy-cuda13x`. Select the native
CUDA build and matching extra using the [README recipe](../README.md#build-it).
The extras conflict in `pyproject.toml`, so uv rejects selecting both.

An extra cannot change the files of the wheel that declares it, so the wheel
carries its native payloads under distinct names in `cugeo/proj/`:

- `libcugeo_proj.so`, the host-only library, in every wheel;
- `libcugeo_proj_cuda12.so` or `libcugeo_proj_cuda13.so`, a full library built
  with that CUDA major.

A default source build or a host-only prebuilt build carries the host library
alone. A CUDA source build carries the host library and the one CUDA major
`CUGEO_PROJ_CUDA_MAJOR` selects. Only the prebuilt assembly
([below](#build-a-wheel)) carries both CUDA majors.

The Python loader, `cugeo/proj/_native.py`, selects a library without importing
CuPy or probing the CUDA driver:

1. `CUGEO_PROJ_LIBRARY`, when set;
2. when `CUGEO_GEOMETRY_CUDF_LIBRARY` names a cugeo-geometry native image built with
   cugeo-proj, the `libcugeo_proj.so` that image links;
3. the installed editable distribution's payload set, when importing its
   checkout;
4. the payloads packaged beside the Python module;
5. in an uninstalled source checkout, `target/debug/libcugeo_proj.so`, then
   `target/release/libcugeo_proj.so`. Editable installs do not select these
   checkout outputs unless `CUGEO_PROJ_LIBRARY` names one explicitly.

For step 2 the loader loads the image with the dynamic loader, so the
process maps that image's cugeo-proj library and CUDA runtime whether
cugeo-geometry or `cugeo.proj` loads first. An image built without cugeo-proj
leaves the selection to the later steps; an image that does not load raises
`ImportError`.

For either installed payload set, the loader selects the CUDA library matching
`cupy-cuda12x` or `cupy-cuda13x`, or the host library when no CUDA extra is
installed. A host-only set remains usable with an unrelated CuPy installation.

Editable installs keep Python sources in the checkout and copy native libraries
into the installed distribution's `.dist-info/native/` directory. Keeping
native files there lets Python imports reach the editable sources from any
working directory. The loader validates these payloads against the distribution's
`RECORD` hashes before selection. Two environments can install from the same
checkout with different native builds; rebuilding or reinstalling one leaves
the other's native bytes and selection intact. Cargo outputs under
`target/python-wheel/` are build intermediates.

uv caches source wheels using source files and the explicit native build
environment variables. Keep those variables set for every command that syncs
the CUDA environment, including `uv run`; otherwise uv can replace the CUDA
payload with a host-only build. Use `uv run --no-sync` to keep the installed
payload without syncing.

uv does not track the contents of prebuilt libraries or toolchains at their
paths, or changes to implicit compiler and library discovery through `PATH`
and `pkg-config`. After changing these, use a clean Cargo target directory and
`uv sync --reinstall-package cugeo-proj` with the intended build selection and
extras, such as `--extra cu13 --extra test` for the README's CUDA 13 setup.

The loader raises `ImportError` when both CuPy distributions are installed,
when an installed set has CUDA payloads but lacks the installed extra's major,
when an editable payload or its hash is missing or changed (reinstall to
repair), and when no library is found. Without `CUGEO_GEOMETRY_CUDF_LIBRARY`, a wheel
without a CUDA extra installed runs on the host and does not load the CUDA
driver or runtime.

The wheel holds ahead-of-time kernels. Installing or importing it never invokes
Cargo, rustc, NVCC, NVRTC or a CUDA code generator.

`cugeo.proj.native_library_path()` returns the selected native payload for
consumers that share this service. Once Python has loaded a payload, discovery
returns that same payload. Consumers load it and use the installed
`cugeo/proj/crs.h` interface rather than packaging another copy or selecting a
separate database. If an automatically selected CUDA payload cannot load and
its CUDA driver or runtime dependency is unavailable, the loader uses the
installed host payload. Both payloads must match their installed SHA-256
records. CRS and NumPy calls remain available; the host payload reports CUDA
as unavailable. Every consumer retains this host selection for the
process lifetime. An explicit `CUGEO_PROJ_LIBRARY` never falls back, and ABI or
package-record failures raise `ImportError`.

The host payload supports `cugeo.proj.CRS` without initializing CUDA. PROJ,
its discoverable database and matching libtiff remain system prerequisites.
Neither the Python wheel nor CRS construction downloads a database or grids.

## Build a dependent project from the checkout

cugeo-raster and cugeo-geometry declare `cugeo-proj` by distribution name, and
no package index holds it. A pip or uv invocation that resolves that name or
builds with build isolation can look it up on a configured index. The supported
source workflow builds cugeo-proj from this checkout into the target
environment, then builds the dependent project in that environment without
dependency lookup, an index or build isolation. cugeo-raster's build imports
cugeo-proj, so it must run in the environment that holds it.

From the repository root, after installing the requirements of both projects
(`affine` and `numpy` for Raster; `maturin` and `numpy` for Geometry):

```bash
uv pip install --python ENV/bin/python --no-deps --no-index --no-build-isolation ./cugeo-proj
uv run tools/proj_install.py install ENV/bin/python ./cugeo-raster
```

`proj_install.py install` refuses to build the target unless the environment
holds cugeo-proj installed from this checkout and its loader selects a native
library inside that environment; `check` makes the same test alone and prints
the version, origin and SHA-256 of the library in use. CUDA payloads and
extras install as the sections above describe, from the same checkout.
`uv sync` and `uv build` in a library directory keep resolving the sibling
through `tool.uv.sources`. `proj_install.py qualify raster|geometry` runs the
workflow in fresh environments with cugeo-proj present and absent.

## Build a wheel

The default command builds the host-only library and installs it as
`cugeo/proj/libcugeo_proj.so`:

```bash
python3 -m build --wheel
```

The wheel also installs the Python sources, package metadata, `LICENSE`, `NOTICE`, and
`THIRD_PARTY_NOTICES.md`. The host library dynamically links PROJ, so the
target machine must provide a compatible PROJ 9.4+ runtime and database.
The host library also dynamically links libtiff 4.5.1 or newer. It decodes
geodetic grids with it. PROJ geodetic grids use DEFLATE compression, so that
libtiff needs zlib or libdeflate support. A grid whose codec is absent fails
preparation with the libtiff error. The wheel does not bundle libtiff or its
codecs.

For a CUDA source build, set `CUGEO_PROJ_BUILD_CUDA=1` to opt into
an ahead-of-time CUDA build, set `CUGEO_PROJ_CUDA_MAJOR` to the toolkit major, and
select the matching versioned extra. The build machine needs Rust 1.85.1, a
C/C++ toolchain, and NVCC. `CUDACXX` selects NVCC, and
`CUGEO_PROJ_CUDA_ARCHS` selects the embedded SASS and PTX targets:

```bash
CUGEO_PROJ_BUILD_CUDA=1 \
CUGEO_PROJ_CUDA_MAJOR=13 \
CUDACXX=/usr/local/cuda/bin/nvcc \
CUGEO_PROJ_CUDA_ARCHS=89 \
python3 -m pip wheel '.[cu13]'
```

Without `CUGEO_PROJ_CUDA_ARCHS`, CUDA source builds target `sm_75`, `sm_89`,
`sm_90`, and `sm_100`, with `compute_75` PTX. `sm_100` needs CUDA 12.8 or
newer. Older toolkits omit that default target and emit a build warning. An
explicit target known to the contract must be compatible with the selected
toolkit.

This builds a host fallback plus one locally selected versioned CUDA payload.
Installing or importing the resulting wheel does not invoke NVCC, NVRTC,
cuda-oxide, Cargo, or a Rust device toolchain. Execution still needs a
compatible NVIDIA driver and CUDA runtime; the Python device adapter also uses
the matching `cugeo-proj[cu12]` or `cugeo-proj[cu13]` CuPy dependency for arrays and
streams.

To reuse a prebuilt CUDA library for a single declared lane:

```bash
CUGEO_PROJ_BUILD_CUDA=1 \
CUGEO_PROJ_CUDA_MAJOR=13 \
CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY=/artifacts/cu13/libcugeo_proj.so \
python3 -m build --wheel
```

The backend validates the CUDA payload against the declared major, then builds
its host payload from source. Set `CUGEO_PROJ_PREBUILT_LIBRARY` as well to reuse
a host-only library. CUDA 12 uses the corresponding major and variable. A
prebuilt input for another major is rejected in a declared single lane.

To assemble the host and both CUDA inputs without a single-lane declaration:

```bash
CUGEO_PROJ_PREBUILT_LIBRARY=/artifacts/host/libcugeo_proj.so \
CUGEO_PROJ_PREBUILT_CUDA12_LIBRARY=/artifacts/cu12/libcugeo_proj.so \
CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY=/artifacts/cu13/libcugeo_proj.so \
python3 -m build --wheel
```

The assembly path requires both majors and copies each library to its
versioned package name. Assembly uses `readelf` to verify the direct ELF
dependencies before copying: the host payload must have no CUDA dependency,
and each CUDA payload must depend on the driver and its matching runtime major.
Partial major sets and mismatched inputs are rejected. An ordinary source
build and a host-only prebuilt build remove stale CUDA payloads from the wheel
staging tree.

Build the source distribution with:

```bash
python3 -m build --sdist
```

`MANIFEST.in` explicitly includes the Cargo manifests and lockfile, `build.rs`,
Rust sources, public headers, CUDA sources, operation registry, licensing
ledgers, Python package, licenses, version, and build metadata. The sdist can
therefore be built without the repository checkout. An offline machine must
already have the Python build requirements and locked Cargo crates available;
set `CUGEO_PROJ_CARGO_OFFLINE=1` to pass Cargo's `--offline` flag and prevent
registry access during the wheel build. Use the frontend without build
isolation when those requirements are already installed:

```bash
CUGEO_PROJ_CARGO_OFFLINE=1 python3 -m build --wheel --no-isolation
```

Run the distribution validator on either artifact:

```bash
python3 tools/artifact_inventory.py dist/cugeo_proj-0.1.0-*.whl
python3 tools/artifact_inventory.py dist/cugeo_proj-0.1.0.tar.gz
python3 tools/artifact_inventory.py \
  --expect-cuda-arch 89 dist/cugeo_proj-0.1.0-*.whl
```

It rejects a wheel missing either installed notice, rejects an sdist missing a
required source-build input, hashes the archive and each member, and writes an
SPDX 2.3 file inventory beside the artifact. The CUDA check also requires the
complete host/CUDA-12/CUDA-13 layout and inspects each CUDA ELF and embedded
cubin: it requires the driver, matching `libcudart.so.<major>`, and requested
SASS architecture while rejecting NVRTC or cuda-oxide dynamic dependencies and
bundled compiler tools. The SPDX package deliberately
uses `NOASSERTION` for concluded licensing because the tool inventories bytes;
it does not perform license scanning. Declared Apache-2.0 and MIT terms follow
the package metadata and bundled third-party notice.
