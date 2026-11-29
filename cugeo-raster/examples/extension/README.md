<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Compose installed host operations

Build a consumer library that copies a UInt16 image into caller scratch and
samples it one source column to the right. Rust composes the installed public
C ABI. C++ and Python only marshal views. The consumer is an application
artifact outside the cugeo-raster distribution; no plugin registration occurs.

## Requirements

Use Linux LP64, Rust 1.85.1, C11/C++20 compilers, Python 3.11 or newer, NumPy 2,
Cargo, Git and the binutils tools `nm`, `readelf`, `ldd` and `objcopy`.
`CUGEO_RASTER_PREFIX` must name an existing isolated installation containing:

- `include/cugeo/raster/` public C/C++ headers;
- `lib/libcugeo_raster.so` and its matching `libcugeo_proj.so` base service;
- a Python environment at `bin/python`, with matching installed `cugeo.raster`
  and `cugeo.proj` packages and their normal dependencies.

The [native installation guide](../../docs/cpp-api.md#install-a-native-development-prefix)
and [feature installation guide](../../docs/how-to/install.md) describe these
artifacts. Install the matching Python packages into a virtual environment at
the native prefix. Native and wheel raster/proj libraries must have identical
bytes. A source checkout or editable product import is not an installation.
Provide PROJ's existing runtime/database requirements; this example downloads
nothing and needs no CUDA, auxiliary table or external sensor model.

Materialize the pinned, gitignored
`tests/data/sentinel2_bgr_10m_1001x1001.tif` before running the commands below.
Follow the [fixture acquisition and provenance instructions](../../tests/data/README.md#sentinel2_bgr_10m_1001x1001tif)
and [development prerequisites](../../README.md#development-checks).
Acquisition is an explicit prerequisite; the consumer run itself is offline
and never fetches a missing input.

## Run the consumers

From `cugeo-raster/`, with the library uv environment and a standard prefix:

```console
uv run --no-sync env PYTHON=python tools/test-extension-consumer.sh --selection standard --prefix "$CUGEO_RASTER_PREFIX"
uv run --no-sync env PYTHON=python tools/test-extension-consumer.sh --selection standard --prefix "$CUGEO_RASTER_PREFIX" --negative-controls
```

Point `CUGEO_RASTER_PREFIX` at a core-only installation to run the same code:

```console
uv run --no-sync env PYTHON=python tools/test-extension-consumer.sh --selection core-only --prefix "$CUGEO_RASTER_PREFIX"
```

The runner copies the example and installation into a new temporary directory.
It builds the dependency-free Rust cdylib, installs its header/library/wrapper,
checks narrow mirrors against the installed C header, and runs C, C++, Rust
and Python callers there. Inputs are read-only; no shared installation changes.
The source manifest `native/Cargo.toml.in` becomes `Cargo.toml` only in that
staged copy, so Cargo source packaging retains this example rather than
excluding a nested package. The printed `result.json` names the retained command
logs, artifact hashes, comparison populations and negative controls. Set
`CUGEO_RASTER_EXTENSION_CONSUMER_ROOT` to choose the temporary-output parent.
Missing tools, output, layouts or comparisons fail; nothing silently skips.
The output parent must resolve outside source trees, Git checkouts and the
supplied installation, including when selected through `TMPDIR` or a symlink.

## Select the shared libraries for Python

To use the installed example in an application, set `CUGEO_RASTER_PREFIX` to
the `installed_prefix` reported by the runner. Set these public library paths
in the shell **before starting Python or importing either package**:

```console
export CUGEO_RASTER_LIBRARY="$CUGEO_RASTER_PREFIX/lib/libcugeo_raster.so"
export CUGEO_PROJ_LIBRARY="$CUGEO_RASTER_PREFIX/lib/libcugeo_proj.so"
export CUGEO_RASTER_EXAMPLE_LIBRARY="$CUGEO_RASTER_PREFIX/lib/libcugeo_raster_example.so"
export LD_LIBRARY_PATH="$CUGEO_RASTER_PREFIX/lib"
```

The example wrapper finds its library through
`CUGEO_RASTER_EXAMPLE_LIBRARY`. The core/proj selections and loader path make
ordinary `cugeo.raster` calls and the example use the same installed native
instances. Matching wheel/native bytes alone do not merge their different
file paths: the default Python wheel loader can load another core copy.
Do not pass core handles between separately loaded instances.

For each fresh Python child the runner clears inherited library/preload/Python
path overrides and applies exactly this four-variable setup to its private
installation. It executes real calls with core first and example first, and
checks actual process mappings contain exactly one raster/proj pair.

## Check the results

All callers check the full 2-by-3-by-2 case, including unchanged source and all
padding. Literal BIP source values are
`[1,101,2,102,3,103,4,104,5,105,6,106]`. Expected output bands are
`[[2,3,0],[5,6,0]]` and `[[102,103,0],[105,106,0]]`; pixel statuses are
`[0,0,1,0,0,1]`. The independent oracle indexes the source integers, without
asking cuGeo for expected values. Scratch is independently checked against
the unshifted source. Guard values surround padded BSQ rows/bands and status.

The C caller also tests malformed descriptors, empty/mismatched domains,
short raster/status capacities and unsupported dtypes. Core status codes pass
through unchanged. Valid full-storage destination width/height mismatches test
the example's domain refusal independently of core capacity admission. A public
forwarding observer checks that success and post-create failures leave no
live plan; it forwards each operation to the actual core. The negative run
withholds a required dynamic symbol in a private copy of the real core DSO,
verifies the loader selected it, and requires
a symbol-lookup failure. A separately compiled wrong expectation must fail the
actual comparator. Output/population/artifact/import controls and restored
positive runs complete the check. Real Python calls with missing/extra ABI
records/fields must fail the C-derived report check. Private wheel raster/proj
substitutions fail the actual installed identity checks before consumer calls.

The runner stages the repository's existing generic TIFF and synthetic SAFE
fixtures explicitly. Python and Rust's common C ABI caller open core SAFE catalogs in both selections.
The selected reader survives product closure. Processing omission is checked
separately through a valid workspace query returning code 2.
The SAFE fixtures are first-party synthetic data. The generic TIFF is an
adapted Copernicus crop; preserve the
[fixture provenance and source notice](../../tests/data/README.md) and
[synthetic fixture record](../../tests/data/sentinel2_safe/README.md).
Result files identify their actual bytes. These checks establish no authentic
SAFE profile or physical accuracy.

## Interfaces and ownership

| File | Responsibility |
| --- | --- |
| `native/src/lib.rs` | Sole layout-copy/affine composition and plan release |
| `native/src/abi.rs` | Narrow public C mirrors, verified by installed-header probes |
| `include/cugeo/raster/example.h` | Borrowed host storage, domain, completion and error contract |
| `include/cugeo/raster/example.hpp` | Public raster view/error marshalling |
| `cugeo_raster_example.py` | CHW NumPy/ctypes marshalling and numeric errors |
| `consumers/` | Executed independent analytic checks |
| `validate.py`, `probes.py`, `controls.py` | Isolated build/install, real ABI checks and failure controls |

All descriptors and storage remain caller-owned and mutually disjoint. The
host call is synchronous. Scratch may be written before a later failure;
there is no rollback guarantee. Core validates each operation's strides,
extents and type admission. The example adds only its matching nonempty
UInt16 domain. It allocates no image buffer, returns no handle and exposes no
receipt or admission-budget argument. Core plan/status metadata can allocate;
the local copy receipt is not an end-to-end receipt. No CUDA stream exists here.

To add maintained first-party processing code, follow the
[extension author guide](../../docs/how-to/author-extension.md) and
[extension contract](../../docs/reference/extensions.md). A maintained extension
is feature-selected inside the one main library and coordinated distribution.
This separately built consumer does not add an extension identifier, feature,
Python project, core copy or dynamic plugin loader.
