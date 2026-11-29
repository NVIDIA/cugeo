<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# C ABI snapshots

`tools/test-abi.sh` checks the C ABI and its language bindings:

- `include/cugeo/raster/raster.h` compiles as a standalone C11 header and the C++ facade
  compiles under C++20 with
  strict warnings;
- every stable function has a normalized declaration snapshot and a
  compiler-checked function-pointer type match in both C11 and C++20, including
  any calling-convention token in the declaration;
- every named public enum has snapshotted size, alignment, and enumerator
  values in both languages, alongside the ABI version, error capacity, and
  composite-product flags;
- every concrete public record is discovered from the header and compared by
  size, alignment, and every field offset in both languages;
- Rust and ctypes mirrors listed in `tests/abi/mirrors.json` are compared by
  size, alignment, and every field offset against `tests/abi/snapshots/layout-lp64.txt`,
  after the C/C++ probes verify that pin;
- every stable `cugeo_raster_*` declaration matches the exact exported-symbol
  allowlist from the default ELF shared library. Optional stable entry points
  are expected to remain exported as feature-disabled stubs; and
- all Rust `#[no_mangle]` C exports match the union of the stable allowlist and
  an explicitly classified experimental allowlist.

The only current experimental export is `cugeo_raster_npp_affine_u16`. It is
feature-gated, intentionally absent from `cugeo/raster/raster.h`, returns a raw NPP
status, and is documented in its Rust implementation as a comparison surface
outside the stable ABI. Requiring an NPP/CUDA build in the host ABI check would
make the stable contract depend on an experimental SDK, so this test snapshots
its Rust export declaration but does not binary-check an NPP-enabled artifact.

RPC grid coordinate projection uses the public cugeo-proj Transformer;
`src/proj_abi.rs` is raster's native mirror of that library's ABI.

The committed layout snapshot is the current LP64 ABI. The stable binary
symbol probe is currently ELF/Linux-specific. A deliberate additive API change
must update the corresponding snapshot in the same reviewed change; never
regenerate a golden file merely to make an unexplained failure pass.

After an intended record or layout change, update the affected snapshots from
the compiled header and the mirror identities in `tests/abi/mirrors.json`.
Regenerate the Rust guards in `tests/abi/generated/` and check them and the
ctypes mirrors from `cugeo-raster/`:

```console
uv run python tests/abi/inspect_header.py mirror-generate include/cugeo/raster/raster.h
uv run python tests/abi/inspect_header.py mirror-check include/cugeo/raster/raster.h
```

Run the focused ABI check from the same directory:

```console
tools/test-abi.sh
```

`tools/test-native.sh` also runs it after building the default shared library.
Rust item paths and Python export lists are protected separately by
`tools/test-api-surface.sh`; see `tests/api/README.md`.
