<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Golden dataset-read examples

These examples show the ordinary dataset API across
Rust, C, C++, and Python. Every example starts with the same task against
`tests/data/sentinel2_bgr_10m_1001x1001.tif`: open the dataset, inspect image
0, read the window `(x=10, y=20, width=3, height=2)` into caller-owned
UInt16 storage, and close the dataset. The Rust and C++ golden programs also
submit two same-dataset destinations through one immutable native batch plan
and identity-warp the exact source values on the host.

There are four distinct kinds of snippets below:

- **Canonical API — executable:** the typed Rust/C dataset, metadata,
  memory-view, and destination-aware planning surface. The Rust program also
  covers the batch plan and canonical `cugeo_raster::warp` namespace.
- **Compatibility API — executable:** the compatibility (`CA`) spellings, which
  delegate to the canonical items.
- **Python facade — executable:** the ordinary read-only facade over the same
  native owner, typed metadata records, batch plan, and affine plan.
- **C and C++ host workflows — executable:** the stable C11 ABI and header-only
  C++20 facade. Their golden programs additionally exercise native read-many
  and host affine warp before explicit close/release.

The shared memory meaning is independent of language: logical indexing is
`(row, column, band)` and strides are authoritative. The short examples use
packed BIP (`band_stride=2`, `pixel_stride=6`, `row_stride=18` bytes); the C
golden deliberately uses padded BIP and BSQ destinations. Opening and reading
never implies band reordering, color conversion, or backend fallback.

The host examples use the [portable TIFF decoder](portable-tiff-decode.md#supported-execution),
whose profile contract covers uncompressed, LZW, and Deflate reads and their
predictor, sample-type, storage, and stride conditions. They do not exercise
the optional GPU codecs; see the [I/O capability matrix](capabilities.md#raster-io-capability-matrix)
for those routes.

## Rust

### Canonical API — executable

The complete checked-in program is [`examples/native.rs`](../examples/native.rs).
It opens the typed `Dataset`, checks image and CRS metadata, builds an
immutable same-dataset `ReadBatchPlan`, and calls `Dataset::read_many_into`
exactly once for two caller-owned native BIP views. It verifies both outputs
against the fixture's exact UInt16 oracle, checks that the native TIFF receipt
reports zero conversion bytes, and performs an identity host warp through
`cugeo_raster::warp::{AffinePlan, Interpolation, WarpOptions}` and typed
`cugeo_raster::memory` views. Explicit `drop` calls synchronously close the batch
worker owner and dataset file owner.

Run the executable from a source checkout:

```console
cargo run --locked --example native -- \
  tests/data/sentinel2_bgr_10m_1001x1001.tif
```

Its in-file test is included by the all-target Cargo matrix and can be run
directly with `cargo test --locked --example native`. The Cargo source package
contains the example. `tools/test-rust-package.sh` extracts that artifact and
runs the packaged example against the separately materialized checkout fixture.
The fixture acquisition and provenance instructions are in
[the fixture guide](../tests/data/README.md#sentinel2_bgr_10m_1001x1001tif).

`Dataset` and `Window` remain available at the crate root, as does
`RasterViewMut`. The canonical modules are useful when exploring the wider
surface: dataset and batch types live under `io`, raster descriptors and
explicit layout copies under `memory`, and sampling plans under `warp`.

### Advanced low-level API — executable

The flat `RasterSource`/`RasterMut` surface remains available and closes on
drop.

```rust
use cugeo_raster::{DataType, RasterMut, RasterSource, Result};

fn main() -> Result<()> {
    let source = RasterSource::open(
        "tests/data/sentinel2_bgr_10m_1001x1001.tif",
    )?;
    let image = &source.info().images[0];
    println!("{}x{}, {} bands", image.width, image.height, image.bands);

    let mut pixels = [0_u16; 18];
    let mut out = unsafe {
        RasterMut::from_raw(
            pixels.as_mut_ptr().cast(),
            std::mem::size_of_val(&pixels),
            3, 2, 3,
            18, 6, 2,
            DataType::U16,
        )?
    };
    source.read_host(0, [10, 20, 3, 2], &mut out)?;
    drop(source);
    Ok(())
}
```

## C

### Canonical API — executable (C11)

The complete checked program is [`examples/native.c`](../examples/native.c).
It uses only `<cugeo/raster/raster.h>` and C11. Build and run it directly against the
source-tree shared library with:

```sh
cc -std=c11 -pedantic-errors -Wall -Wextra -Werror -Wconversion \
  -Wsign-conversion -Wshadow -Wstrict-prototypes -Wmissing-prototypes \
  -Iinclude examples/native.c -Ltarget/debug \
  -Wl,-rpath,"$PWD/target/debug" -lcugeo_raster -o cugeo-raster-c-golden
./cugeo-raster-c-golden tests/data/sentinel2_bgr_10m_1001x1001.tif
```

The program opens one typed dataset owner; checks dataset, image, and
georeference records; plans two same-dataset requests; and passes both request
records, two distinct caller allocations, the result array, and receipt through
one `cugeo_raster_dataset_read_many_v1` call. The first destination is padded BIP
and the second is padded BSQ. It then creates an independent affine plan and
identity-warps the first read into a third padded caller buffer with a
caller-owned status array.

The fixture expectations are intentionally exact. Request/result order is
`request_id` 41 then 7, both results are `CUGEO_RASTER_READ_COMPLETED`, and all six
warp statuses are `CUGEO_RASTER_PIXEL_VALID`. The logical BIP pixel rows are:

| Window | Row 0 | Row 1 |
| --- | --- | --- |
| `(10, 20, 3, 2)` | `(809,555,335) (816,554,329) (815,556,341)` | `(803,555,330) (801,550,331) (791,543,333)` |
| `(13, 20, 3, 2)` | `(816,546,325) (809,550,323) (831,569,340)` | `(799,548,334) (814,557,340) (810,560,342)` |

Every row/plane/status padding byte or sample remains at its sentinel, and a
result-capacity tail record remains byte-for-byte untouched. Cleanup releases
the affine plan, batch plan, and dataset, sets each local handle to null, and
calls the corresponding release again to exercise the documented null-safe
path. `tools/test-c.sh` runs this source consumer and an installed-location
copy against a staged header/shared library under strict GCC and Clang when
available. `tools/test-wheel.sh` repeats the installed-location test against
the wheel contents. Both scripts reject a default shared library that loads
GDAL; this workflow uses the native TIFF backend and exposes no codec batch or
allocator API.

### Compatibility API — executable (C11)

This example uses the preserved JSON inspection and legacy imagery descriptor,
then reads into caller-owned storage.

```c
#include "cugeo/raster/raster.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  cugeo_raster_error error = {.abi_size = sizeof(error)};
  cugeo_raster_dataset *source = NULL;
  char *info = NULL;
  int exit_code = 1;

  if (cugeo_raster_dataset_open_v1(
          "tests/data/sentinel2_bgr_10m_1001x1001.tif",
          &source, &error) != CUGEO_RASTER_SUCCESS) {
    fprintf(stderr, "%s\n", error.message);
    goto cleanup;
  }

  size_t required = 0;
  if (cugeo_raster_raster_source_explain(
          source, NULL, 0, &required, &error) != CUGEO_RASTER_SUCCESS) {
    fprintf(stderr, "%s\n", error.message);
    goto cleanup;
  }
  info = malloc(required);
  if (info == NULL || cugeo_raster_raster_source_explain(
          source, info, required, &required, &error) != CUGEO_RASTER_SUCCESS) {
    fprintf(stderr, "%s\n", info == NULL ? "allocation failed" : error.message);
    goto cleanup;
  }
  puts(info);

  uint16_t pixels[2][3][3] = {0};
  cugeo_raster_window window = {
      .abi_size = sizeof(window), .x = 10, .y = 20, .width = 3, .height = 2};
  cugeo_raster_raster out = {
      .abi_size = sizeof(out),
      .dtype = CUGEO_RASTER_UINT16,
      .data = pixels,
      .extent_bytes = sizeof(pixels),
      .width = 3,
      .height = 2,
      .bands = 3,
      .row_stride_bytes = 18,
      .pixel_stride_bytes = 6,
      .band_stride_bytes = 2,
  };
  if (cugeo_raster_raster_source_read_host(
          source, 0, &window, &out, &error) != CUGEO_RASTER_SUCCESS) {
    fprintf(stderr, "%s\n", error.message);
    goto cleanup;
  }
  exit_code = 0;

cleanup:
  free(info);
  cugeo_raster_dataset_release_v1(source); /* null-safe */
  return exit_code;
}
```

## C++

### C++ host facade — executable

`include/cugeo/raster/raster.hpp` wraps the typed C ABI with move-only RAII owners and
non-owning caller-memory views. Typed metadata and plans are C records, not
JSON reinterpretations. Its advanced namespaces additionally own the public
prepared/session/CUDA-execution handles with explicit query, wait, and close;
scalar codec owners stay under `cugeo::raster::io::nvtiff` and
`cugeo::raster::io::nvimagecodec`. The nvTIFF namespace also owns the generic
device-read plan/prepared/execution/bounded-pool lifecycle without exposing a
foreign codec type. The portable golden below remains host-only so it runs
against the default wheel without creating a CUDA context; the two-stream GPU
lifecycle oracle is `tests/nvtiff_pool_runtime.cu`.

```cpp
#include <cugeo/raster/raster.hpp>

#include <array>
#include <cstdint>
#include <vector>

int main() {
  auto dataset = cugeo::raster::dataset::open(
      "tests/data/sentinel2_bgr_10m_1001x1001.tif");
  const auto image = dataset.image(0);              // typed C record
  const cugeo::raster::window window(10, 20, 3, 2);
  std::array<std::uint16_t, 18> pixels{};
  std::array<std::uint16_t, 18> second{};
  auto out = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
      pixels.data(), pixels.size(), 3, 2,
      static_cast<std::size_t>(image.bands));
  auto second_out = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
      second.data(), second.size(), 3, 2,
      static_cast<std::size_t>(image.bands));

  const auto plan = dataset.plan_read(0, window, out);
  if (plan.executable == 0)
    return 2;
  dataset.read_into(0, window, out);

  const std::vector<cugeo::raster::read_request_spec> specs = {
      cugeo::raster::make_read_request_spec(1, 0, window, out),
      cugeo::raster::make_read_request_spec(2, 0, window, second_out),
  };
  cugeo::raster::io::read_policy policy;
  policy.select_backend(cugeo::raster::io::backend_policy::native_tiff);
  auto batch = dataset.plan_reads(specs, policy);
  const std::vector<cugeo::raster::read_request> requests = {
      cugeo::raster::make_read_request(1, 0, window, out),
      cugeo::raster::make_read_request(2, 0, window, second_out),
  };
  const auto outcome = batch.read_many(requests);
  if (outcome.receipt.completion != CUGEO_RASTER_READ_BATCH_COMPLETE)
    return 3;

  std::array<std::uint16_t, 18> warped{};
  auto source = cugeo::raster::raster_view<const std::uint16_t>::packed_bip(
      pixels.data(), pixels.size(), 3, 2, 3);
  auto destination = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
      warped.data(), warped.size(), 3, 2, 3);
  auto warp = cugeo::raster::affine_warp::create<std::uint16_t>(
      3, 2, 3, 2, 3, {0, 1, 0, 0, 0, 1});
  std::array<std::uint8_t, 6> status{};
  warp.execute(source, destination, {}, {}, {status.data(), status.size()});

  warp.close();
  batch.close();
  dataset.close();                                  // also automatic on drop
  return 0;
}
```

The complete checked program is [`examples/native.cpp`](../examples/native.cpp).

### C ABI from C++ — executable

C++ callers may also use the C ABI and its explicit `release` lifecycle
directly.

```cpp
#include "cugeo/raster/raster.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_dataset *source = nullptr;
  auto close = [&] { cugeo_raster_dataset_release_v1(source); };

  if (cugeo_raster_dataset_open_v1(
          "tests/data/sentinel2_bgr_10m_1001x1001.tif",
          &source, &error) != CUGEO_RASTER_SUCCESS) {
    std::cerr << error.message << '\n';
    return 1;
  }

  std::size_t required = 0;
  if (cugeo_raster_raster_source_explain(
          source, nullptr, 0, &required, &error) != CUGEO_RASTER_SUCCESS) {
    std::cerr << error.message << '\n';
    close();
    return 1;
  }
  std::vector<char> info(required);
  if (cugeo_raster_raster_source_explain(
          source, info.data(), info.size(), &required, &error) != CUGEO_RASTER_SUCCESS) {
    std::cerr << error.message << '\n';
    close();
    return 1;
  }
  std::cout << info.data() << '\n';

  std::array<std::uint16_t, 18> pixels{};
  cugeo_raster_window window{};
  window.abi_size = sizeof(window);
  window.x = 10;
  window.y = 20;
  window.width = 3;
  window.height = 2;
  cugeo_raster_raster out{};
  out.abi_size = sizeof(out);
  out.dtype = CUGEO_RASTER_UINT16;
  out.data = pixels.data();
  out.extent_bytes = sizeof(pixels);
  out.width = 3;
  out.height = 2;
  out.bands = 3;
  out.row_stride_bytes = 18;
  out.pixel_stride_bytes = 6;
  out.band_stride_bytes = 2;
  const auto status = cugeo_raster_raster_source_read_host(
      source, 0, &window, &out, &error);
  if (status != CUGEO_RASTER_SUCCESS)
    std::cerr << error.message << '\n';
  close();
  return status == CUGEO_RASTER_SUCCESS ? 0 : 1;
}
```

## Python

### Ordinary facade — installed executable

`cugeo.raster.open`, `DatasetReader`, `cugeo.raster.windows.Window`, and `Layout` are implemented.
This is a Rasterio-familiar API, not a claim of drop-in Rasterio behavior.

```python
import numpy as np
import cugeo.raster

expected = np.array([
    [[809, 555, 335], [816, 554, 329], [815, 556, 341]],
    [[803, 555, 330], [801, 550, 331], [791, 543, 333]],
], dtype=np.uint16).transpose(2, 0, 1)
dataset = cugeo.raster.open("tests/data/sentinel2_bgr_10m_1001x1001.tif")
try:
    image = dataset.metadata.images[0]                    # typed inspection
    window = cugeo.raster.windows.Window(10, 20, 3, 2)
    outputs = tuple(
        np.empty((image.bands, 2, 3), dtype=np.uint16) for _ in range(2)
    )
    requests = (
        cugeo.raster.io.ReadRequest(window, image=0, request_id=901),
        cugeo.raster.io.ReadRequest(window, image=0, request_id=902),
    )
    with dataset.plan_reads(requests, out=outputs) as plan:
        batch = dataset.read_many(plan, out=outputs) # one native batch call
    warped = cugeo.raster.warp_affine(
        outputs[0], cugeo.raster.Affine(1, 0, 0, 0, 1, 0), return_status=True
    )
    np.testing.assert_array_equal(outputs[0], expected)
    np.testing.assert_array_equal(outputs[1], expected)
    np.testing.assert_array_equal(warped.data, expected)
    np.testing.assert_array_equal(warped.validity, True)
    np.testing.assert_array_equal(warped.status, 0)
finally:
    dataset.close()

assert dataset.closed
```

The supplied host CHW output above retains identity and authoritative strides.
Ordinary file reads without `out` allocate CuPy views on the current device.
For host `DatasetReader.read`, one-based `indexes` selects, reorders, or repeats
bands. An integer produces a two-dimensional result; a sequence retains the
band axis. Subsets, reordering, and repetition decode all stored bands into host
staging before copying the requested bands to the output; `return_receipt=True`
exposes the route and copy bytes.

The all-band batch example passes caller-owned destinations to the native
reader, avoiding that extra band-selection staging copy. Compressed TIFF
decoding still uses compressed and decoded chunk buffers before scattering
samples into the destination. JPEG2000 device reads preserve requested source
band order and repetitions. See
[bands, windows, output shape, and resampling](python-api.md#bands-windows-output-shape-and-resampling)
for the operation's conditions. Color conversion and runtime fallback remain
unsupported.
The checked program is [`examples/native.py`](../examples/native.py), and
`tools/test-wheel.sh` runs it from an installed-location copy against the
installed package and shared library.

### Low-level native-owner API — executable

`cugeo.raster.lowlevel.RasterSource` is the canonical explicit native owner.
Inspection and read plans use diagnostic mappings and allocated multiband reads
use CHW, retaining an explicit singleton channel axis.

```python
import numpy as np
import cugeo.raster

with cugeo.raster.lowlevel.RasterSource(
    "tests/data/sentinel2_bgr_10m_1001x1001.tif"
) as source:
    image = source.info["images"][0]
    print(image["width"], image["height"], image["bands"])
    window = cugeo.raster.windows.Window(10, 20, 3, 2)
    print(source.plan_read(window, image=0))
    pixels = np.empty((3, 2, 3), dtype=np.uint16)
    source.read_into(pixels, window, image=0)

assert pixels.shape == (3, 2, 3)
```

## Layout and lifecycle

- The friendly Python noun is `DatasetReader`; explicit `RasterSource` is
  canonical under `cugeo.raster.lowlevel`. The C dataset handle also serves
  the `cugeo_raster_raster_source_*` JSON, host-read and close calls.
- All four surfaces share `image`, `Window`, typed metadata, caller-owned
  raster views, immutable read plans, explicit layout/residency policy, and
  deterministic close/release concepts.
- `Layout` classifies validated strides; it never overrides them. `out`
  therefore selects the actual layout and cannot be silently transposed.
- Typed metadata and plans are the programmatic source of truth. JSON
  `explain` remains diagnostic serialization.
- The implemented multi-window API uses one native `read_many` operation,
  keeps caller order and request IDs, and exposes backend, conversion, and
  memory accounting. Its budget is the total native plan-retained requested
  capacity, while dataset cache state, C-call marshalling allocations, Python
  descriptor storage, and explicit zero device/transfer categories remain
  separately observable. A language-level loop over individual reads is not
  the batch contract; see [the batch-read guide](read-many.md).
- Python's one-shot `warp_affine` creates, executes, and closes the same native affine
  plan represented by `AffineWarp`. `warp.reproject` and `orthorectify` follow that
  pattern only when their native feature-backed host operations are available;
  neither name adds a runtime fallback. `TemporalComposite` preserves the
  existing `Composite` plan identity.
- The [C ABI contract](api-contract.md) defines C records and execution handles.
