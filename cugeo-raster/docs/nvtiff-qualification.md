<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct nvTIFF qualification

cugeo-raster keeps direct nvTIFF as an explicit accelerated TIFF route.
It uses explicit backend selection and caller-owned output, with no host
fallback or implicit layout conversion. Exact pixel comparisons cover valid
input; compressed bitstream integrity follows the backend contract below.

The multi-region and pool cell remains deliberately narrow:

| Axis | Qualified value |
| --- | --- |
| container / byte order | classic TIFF / little endian |
| image | base IFD, orientation 1 |
| organization | stripped, contiguous samples |
| samples | unsigned UInt16 C3 |
| compression / predictor | none / 1 |
| selection | full, odd ROI, and edge ROI |
| output | caller-owned CUDA tight or pitched BIP |
| execution | true multi-region and explicit pool; non-default streams |

For multi-region and pool reads, an overview request, BigTIFF, big-endian
input, tiles, separate planar samples, compressed input, another dtype/band
count outside the UInt8 extension below, or orientation is rejected by the native-parser plan before entering
nvTIFF. Scalar and prepared reads also accept the tiled C1 cell below.
This restriction is intentionally stricter than the installed library's possible capability.
`nvtiffDecodeCheckSupported` may identify candidates, but its acceptance alone
does not establish pixel correctness, destination non-mutation, ownership,
cleanup, or packaging.

The portable LZW/Deflate host reader is the floor. It is not a fallback from an
explicit nvTIFF request and its positive-stride host destinations do not widen
the accelerated pitched-BIP contract.

## Shared decoder ownership

Scalar, prepared, true-batch, device-read and affine nvTIFF execution borrows
reusable slots from the same pool machinery. Prepared objects retain source
metadata without reserving a decoder. Each borrow reopens and validates its
source; it does not cache source pixels by filename. One binding admits one
execution until observed completion. Different explicit pools remain valid.
See [device-read ownership](device-read.md#lifecycle-and-ownership) for finite
resources, context defaults, trim and shutdown. This ownership does not widen
the C1 scalar/prepared or C3 true-batch format profiles.

## Stream ownership

Scalar, prepared and true multi-region reads run SDK work and allocator
callbacks on a decoder-owned non-default CUDA stream. Submission records a
producer event on your caller stream, waits for it on the work stream, and
queues a completion dependency back onto your caller stream. You can enqueue
a consumer there immediately after submission without a host wait.

Keep the caller stream alive through execution completion and prepared close,
as required by the public handle contracts. Retained native decoder state
drains and destroys its own stream during teardown. The batch receipt's
`stream` identifies your caller stream; its allocator receipt's `stream`
identifies the actual work stream used by callbacks. Neither stream implies
zero foreign allocations or transfers.

## Evidence surfaces

Qualification covers the generic true multi-region and explicit decoder-pool
surfaces for this cell. The historical scheduling qualification does not establish every scalar
or prepared format cell. The mandatory rails cover:

- full, odd, and edge windows against checked-in hashes produced by GDAL 3.8.4;
- tight and pitched BIP, padding sentinels, exact addressed extent, and
  one-byte-short capacity rejection;
- a caller-selected non-default stream, preparation-context mismatch,
  repeated prepared reuse, one-in-flight admission, and concurrent prepared
  owners on explicit streams;
- retryable wait/close, failed-submission quiescence, owner retention, and
  fail-stop cleanup when quiescence cannot be proven; and
- one-call multi-region and explicit round-robin pool receipts without
  subbatch splitting, conversion, or fallback.

Receipts distinguish logical output bytes, addressed bytes, caller capacity,
custom allocator requested and pool-reserved high water, and allocation
counts. Physical storage reads, foreign transfers, and foreign device/pinned
allocations remain unknown. Unknown is not zero and continues to block an
automatic decoder-count or concurrency policy.

## Uncompressed UInt8 RGB strips

Scalar, prepared and multi-region reads also admit UInt8 RGB C3, with the same
classic little-endian, contiguous, orientation-1, base-IFD, uncompressed
predictor-1 restrictions. Output retains the source dtype. A tight Python
CHW view over BIP has byte strides `(1, width*3, 3)`; pitched output retains
band stride 1 and pixel stride 3. Source dtype determines addressed extents,
logical byte counts and plan diagnostics on every path.

The focused `tools/test-nvtiff-window.sh` qualifier compares the original
Rasterio RGB byte sample and a GDAL-generated asymmetric 19×17 byte source
against GDAL 3.8.4. It checks full, odd and edge windows, scalar and repeated
band selection, output identity, untouched padding, prepared reuse and
multi-region byte accounting. The shared sampling matrix covers UInt8
fractional/clipped reads, nodata, source/preparation closure, context mismatch,
retryable close and partial submission. The tutorial sessions and preview
use the original TIFF without widening or re-encoding it.

`tools/test-nvtiff-window.sh --memcheck` runs the focused pixel and lifetime
checks under Compute Sanitizer. The full `--initcheck` run reports
initialization errors; it is not an initcheck pass. Printed reports identify
the nvCOMP Deflate kernel described below.

This is format and lifecycle validation, not a repetition of the UInt16
pool scheduling performance qualification. No automatic scheduling policy
or new compressed profile follows from UInt8 admission.

## Tiled UInt16 C1 Deflate reads

Scalar and prepared reads accept this cell, drawn from the Element 84
Sentinel-2 L2A COG profile:

| Axis | Supported value |
| --- | --- |
| container / byte order | classic TIFF / little endian |
| image | base IFD, orientation 1 |
| organization | tiles with nonzero dimensions that are multiples of 16; contiguous samples |
| samples | BlackIsZero unsigned UInt16 C1, no extra samples |
| compression / predictor | Deflate (8 or 32946) / 2 |
| surfaces | scalar and prepared only; multi-region and pool reject it |

The `nvtiff` feature enables this cell in native and packaged builds.
Valid input matches the frozen GDAL 3.8.4 windows for the deterministic
fixtures in `tests/data/nvtiff_c1`. Tight and pitched output, untouched
padding, non-default streams, reuse, one decode in flight, concurrent owners,
context mismatch, and execution-outlives-owner checks cover this route.
`python -m unittest python_tests.test_nvtiff_c1_gpu` passes with nvTIFF
0.9.0.86, nvCOMP 6.0.0.12, CUDA 13.2 and GDAL 3.8.4 on an L40S.
Compute Sanitizer memcheck reports zero errors for this suite and
`test_nvtiff_supported_matrix_preserves_pixels_and_metadata`, including the
Deflate writer cells.

Deflate bitstream integrity is not verified. A corrupt or truncated tile may
return success with undefined pixels, including values indistinguishable
from nodata. This follows nvTIFF's corrupt-input contract.
The behavior reproduces with nvTIFF 0.9.0.86 and nvCOMP 6.0.0.12.
Use the verified nvCOMP reader when tile integrity must be checked.

The [batched nvCOMP Deflate reader](nvcomp-deflate-tiff.md) reads this cell,
and a superset of it, without nvTIFF. It checks each tile's zlib header,
nvCOMP status, size, and Adler-32, and rejects all of these corruptions.

Deflate decode also needs `libnvcomp.so.6`. The `nvtiff` extra installs
`nvidia-libnvcomp-cu13`, and cugeo-raster loads it before nvTIFF.

Run the scalar/prepared fixture and lifecycle tests:

```console
cargo build --locked --no-default-features --features nvtiff --lib
CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU=1 \
  CUGEO_RASTER_LIBRARY=target/debug/libcugeo_raster.so PYTHONPATH=. \
  python3 -m unittest python_tests.test_nvtiff_c1_gpu
PYTHONPATH=. CUGEO_RASTER_LIBRARY=target/debug/libcugeo_raster.so \
  python3 tools/check-element84-sentinel2-cog.py /path/to/B02.tif --device
```

## Ordinary scalar sampling

Ordinary CUDA reads compose the admitted C3 stripped and C1 tiled base-IFD
decoders with the shared native CUDA sampler. Bounded fractional/clipped
nearest and per-axis non-reducing bilinear preserve the binary64 footprint;
integer boundless nearest fills uncovered samples, including wholly outside
requests without a decoder ROI. Direct unchanged integer reads keep their
decoder route. No source profile or arbitrary packing conversion is added.
Bilinear reduction is unsupported on this route.

The focused qualifier checks full source-dtype pixels against GDAL 3.8.4 Warp
and the independent analytic sampler, with Rasterio 1.4.4 dimensions/arguments.
It includes physical singleton images, one-row/column ROIs, nodata, packed
and pitched HW/CHW destinations, explicit streams, early close, context
rejection, retry and partial submission. The shared pixel contract governs
ties-to-even and singleton behavior; ordinary RasterIO filter and mask parity
is not promised. Run `tools/test-nvtiff-window.sh` in the README environment;
its sanitizer modes are `--memcheck` and `--initcheck`.

Sanitizer qualification is incomplete for the pinned Deflate decoder.
With nvTIFF 0.9.0.86 and nvCOMP 6.0.0.12, valid tiled C1 inputs produce
initcheck reports inside nvCOMP's inflate kernel. A standalone nvCOMP decode
reproduces reads of uninitialized decompression-output bytes while returning
the exact independently decoded bytes. Memcheck success and correct pixels
do not establish an initcheck pass or that these reads are harmless.

## Adding a cell

Expand one axis from the current cell at a time, or name one coherent
provider profile such as the tiled C1 cell above. Record the
`nvtiffDecodeCheckSupported` result and library identity, then pass full, odd
ROI, edge ROI, and (when applicable) explicit overview correctness against an
independent oracle. Repeat the complete tight/pitched, stream/context,
reuse/concurrency, failure-cleanup, scalar/prepared/multi-region/pool, receipt,
memory, and packaging matrix. Only then update the public capability row. Automatic routing and concurrency remain separate
decisions.

## nvTIFF dependency and integration limits

The Python extra pins nvTIFF 0.9.0.86 and nvCOMP 6.0.0.12. Native builds
require nvTIFF 0.9 or newer; Deflate and Zstandard require nvCOMP 6 or newer.
See the [nvTIFF release notes](https://docs.nvidia.com/cuda/nvtiff/releasenotes.html#v0-9-0)
and the installed `nvtiff.h` for codec constraints.

| Restriction | Basis in the 0.9 integration |
| --- | --- |
| CUDA GeoTIFF writes accept none, LZW and Deflate | Deflate encoding is exposed through the existing write profile; predictor selection is explicit. |
| Zstandard reads and writes reject | nvTIFF supports both, but the owned TIFF pixel reader and metadata-complete write profile do not implement Zstandard. This is a cugeo-raster gap. |
| JPEG TIFF writes reject | nvTIFF supports lossy UInt8 C1/C3 JPEG; the owned writer provides exact pixel output and has no JPEG quality/subsampling contract. |
| Encoder takes tight BIP, UInt8/UInt16/Float32, C1 or C3–C5 | `nvtiffEncodeParamsSetInputs` accepts image pointers without row pitch; `nvtiffEncodeParamsSetImageInfo` constrains sample formats, photometric interpretation and band count. |
| Encoded tiles have dimensions that are positive multiples of 16 | `nvtiffEncodeParamsSetImageGeometry` requires this. |
| Device COG writes reject | `nvtiffEncode` still accepts one parameter object and produces a complete TIFF; the owned device writer does not assemble overview payloads into COG order. |
| Direct decode keeps the qualified classic/little-endian/base-IFD/C3 cell | nvTIFF can decode more; cugeo-raster lacks the full oracle and lifecycle matrix for those cells. The tiled C1 Deflate cell is enabled with unverified corrupt-input pixels. |
| nvImageCodec uses one framework worker | With nvTIFF 0.9 and nvCOMP 6, the scheduler probe completes with one worker and times out with two. |
| Foreign memory and transfers remain unknown | Allocator callbacks do not enumerate codec bypasses; 0.9 adds no complete accounting API. |

Arbitrary tag writing in 0.9 does not replace the native metadata assembler:
that owner also serves host output and validates every declared GeoTIFF field.
The encoder's single-image, pitch and dtype constraints remain independent of
its ability to write tags.

## Decoder admission audit

The [nvTIFF feature list](https://docs.nvidia.com/cuda/nvtiff/index.html#decoder)
and [release notes](https://docs.nvidia.com/cuda/nvtiff/releasenotes.html#v0-9-0)
describe broader SDK support than the directly validated cells above.
Installed nvTIFF 0.9 headers expose `NVTIFF_OUTPUT_UNCHANGED_I`,
`MAX_NUM_SAMPLES=16`, offset-addressed regions and support probes.
An enum or successful probe alone supplies no independent pixel evidence.

| Axis | SDK support | cugeo-raster delivery and qualification boundary |
| --- | --- | --- |
| Sample type | signed/unsigned integers through 32 bits; Float32 | Direct stripped C3: UInt8 RGB/UInt16. Retained sources: UInt8/UInt16/Float32. Other decoder types lack the complete oracle matrix. |
| Components / planar | up to 16; contiguous/separate | Direct C3 or tiled C1; retained gray/RGB through four components; pitched interleaved output. Wider counts and separate-plane reconstruction lack validation. |
| Compression | none, LZW, PackBits, Deflate, Zstandard, JPEG, JPEG2000 | Direct none C3 / Deflate C1; retained none/LZW/Deflate; verified nvCOMP is a separate owner. Other profiles are outside this qualification. |
| Container | classic TIFF and BigTIFF | Direct/retained nvTIFF require classic little endian. BigTIFF and other byte order remain unqualified by this adapter. |
| IFD / regions | arbitrary IFD offsets including SubIFDs; ROI and batches | Direct base IFD; retained selected image/overview and byte-mask views. Ordinary overview selection has its own validity/finishing contract. |
| Color / orientation | grayscale/RGB and RGB conversion for palette/YCbCr | No implicit color conversion; gray/RGB only on retained sources. Orientation must be 1. Other orientations lack reconstruction semantics and tests. |
| Destination / lifetime | pitched interleaved output; one in-flight decode per decoder | Positive source-type BIP strides, checked extents, stream dependencies and retained owners. General ordinary output uses an explicit finishing stage. |

Native parser admission, Rust scalar/batch plans, C ABI and Python dtype/layout
checks, native source rebinding and enqueue checks all participate. Ordinary
nearest finishing, mask sources and point sampling also consume these owners;
their broader admissions do not qualify the narrower direct batch surface.
Writing and nvImageCodec use separate validators and qualification records.
