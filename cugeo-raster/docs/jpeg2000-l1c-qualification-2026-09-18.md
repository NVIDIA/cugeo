<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct nvJPEG2000 Sentinel-2 L1C qualification

On 2026-09-18 the owned direct nvJPEG2000 path passed an authenticated
Sentinel-2A Level-1C B02 at native resolution, every codestream-reduced full
resolution, and one odd native ROI. Pixels matched independently generated
GDAL 3.8.4 `JP2OpenJPEG` UInt16 bytes exactly. The oracle hashes below are
pinned in `scripts/generate_jpeg2000_product_oracles.py` and
`tools/test-jpeg2000-installed-wheel.py`.

This is an additional input profile, not a relabeling of the earlier
Sentinel-2B L2A result in the
[prepared lifecycle document](jpeg2000-prepared-lifecycle.md#sentinel-2-l2a-qualification).
Success on L1C does not imply arbitrary L1C/L2A products or broader JPEG2000
support.

## Input and oracle

The external archive is the official CDSE/ESA-origin product
`S2A_MSIL1C_20260912T153711_N0512_R111_T19TCG_20260912T204527.SAFE.zip`,
CDSE UUID `5c799cec-427d-4537-ad35-b015e30bca66`. Its 728,358,807 bytes have
SHA-256 `613f32927914f13e922c8e4b256e684b4b1da77b0e3414036cf15fc7793fcde3`
and MD5 `9dedc6ac4376145896457341adfa57c6`. The repository manifest authenticates all
59 SAFE payload checksums. The selected B02 member is 96,062,271 bytes with
SHA-256 `20cc8b4a5a81f91f83fdf2e1ed2acec1e27b18401bb38229c244ad3c71304ac0`.

The bounded parser reports a 10,980-square JP2/GMLJP2 image: one unsigned
15-bit component, 1,024-square tiles, LRCP, one layer, reversible 5x3, and five
resolution levels. GDAL 3.8.4 selected `JP2OpenJPEG` explicitly and emitted
little-endian `GDT_UInt16` bytes:

| discard | shape | oracle SHA-256 |
| ---: | ---: | --- |
| 0 | 10980 x 10980 | `ba136b76baf09af7755801682bd0853cc35e844e69a77dafd35125da8418daff` |
| 1 | 5490 x 5490 | `9084a7b04a827517f45cfba26218ea42a6b97aa715b1f12395d31e09f5b7067c` |
| 2 | 2745 x 2745 | `01ae2ebed058031534a5c57f5aeeba2427d4e9aee0a525508bd8dde0a9e992e2` |
| 3 | 1373 x 1373 | `eb7f3b1461303150ad25188d6436e1288ae5e8a301791933d00cdba1660b1bd8` |
| 4 | 687 x 687 | `0dfcb403b7e3c842c09dd0f3e66772f0c9adffcb2375f5993ffcd93d1f7a43ff` |

The native ROI `(x=137, y=211, width=513, height=377)` hashes to
`cb610d17d597a1833cd77be04f5a08f295b7fa9427b86c23ff20aac71f756be0`.
Generated raw oracle bytes stayed outside Git.

## Source-tree result

The clean executed implementation revision was
`e8fb36df838924ff3aae9e4bf6a0f27843dc625a`. The qualification ran on an
NVIDIA RTX 6000 Ada Generation, UUID
`GPU-2bf97bed-11b7-51da-2c17-94e1946f5b06`, driver 580.126.16 and CUDA
13.1. Direct nvJPEG2000 was package 0.11.0.51; its `libnvjpeg2k.so.0` SHA-256
was `9a0900e9408e23d3733a199aa35667e9b1bbbdc28e942b6759c7a8b2ade366af`.

Preparation read and retained exactly one 96,062,271-byte host snapshot and
took 29.250125 ms. Each destination was caller-owned pitched BIP memory on an
explicit non-default stream. Before timing, the full allocation was poisoned
with `0xa5` and the initialization was synchronized. After completion, the
test copied every pitch byte and confirmed all padding remained `0xa5`.

| selection | pitch (bytes) | first submit / wall (ms) | warm submit / wall (ms) |
| --- | ---: | ---: | ---: |
| d0, 10980 square | 22016 | 1704.802236 / 1712.289064 | 1686.318513 / 1694.105812 |
| d1, 5490 square | 11264 | 1685.020381 / 1692.934610 | 1686.068448 / 1693.826312 |
| d2, 2745 square | 5632 | 1686.437820 / 1694.252089 | 1684.660816 / 1692.323047 |
| d3, 1373 square | 3072 | 1684.284249 / 1692.189104 | 1685.239153 / 1692.921053 |
| d4, 687 square | 1536 | 1680.428922 / 1688.097484 | 1680.873133 / 1688.702943 |
| native ROI, 513 x 377 | 1536 | 0.204977 / 14.436230 | 0.133970 / 15.088159 |

`host_submission_ns` is the native adapter submission interval. The wall
interval surrounds enqueue, a deliberate busy-admission check, query, and
wait. It excludes destination initialization and validation copies. “First”
means the first call for that selection on one retained prepared owner; only
d0 first starts with a fresh owner. “Warm” is the immediate repeat.

Every case reported complete, exact, direct-backend execution, with no
conversion, fallback, or cugeo-raster output allocation. The native d0 first
receipt observed 9,590,784 device-scratch bytes over eight calls and 17,408
pinned bytes over one call. The prepared-owner cumulative counters reached
350,077,952 device bytes over 5,816 calls and 526,252 pinned bytes over 969
calls before the ROI. These are cumulative high-water/call facts, not
per-execution allocation totals. Capacity and controller-wait duration remain
unknown, not zero.

nvJPEG2000 invokes `cudaMalloc`/`cudaFree` and
`cudaHostAlloc`/`cudaFreeHost` callbacks. Those calls may block the host. The
roughly 1.68-second full/reduced submission observations are therefore
reported as measured; enqueue performs no explicit caller-stream synchronize,
but this route is not claimed to be fully host-asynchronous or faster than an
alternative.

The negative preflight requested a reduced-resolution ROI. It returned the
typed `reduced-resolution-roi-unsupported` rejection before native resource
acquisition, preserved the poisoned destination, did not drain earlier work
on the caller stream, and left the prepared owner reusable. The native defense
remains in place.

## Partitioned full-image follow-up

A 2026-09-18 bring-up on the same RTX 6000 Ada split one native image into
tile-aligned, non-overlapping views of one caller-owned pitched allocation.
There was no stitching copy. Every tested partition count reproduced the full
oracle SHA-256. Warm median wall time improved from 1,612.733 ms with one lane
to 287.859 ms with eight and 247.699 ms with sixteen; 32 lanes provided no
additional material gain. Eight is therefore the ordinary default for this
qualified 10,980-square profile, while higher concurrency remains explicit.

The original bring-up used one retained snapshot per lane and exposed why that
does not scale. The product path now shares one 96,062,271-byte immutable
snapshot among all live lane owners and applies aggregate device/pinned scratch
ceilings. The caller-owned output is separate from those ceilings. This
follow-up was measured as exploratory evidence.

The completed ordinary-API path was then measured from an optimized build at
revision `40e83d87d71bf1d4043e08782cf50df9fbf92f70` plus the documented dirty
worktree on the same GPU and driver. The call supplied only `indexes=1`, a
caller-owned CUDA Array Interface output, and `return_receipt=True`; backend,
context, producer stream, capacities, and partition count came from defaults.
It selected eight lanes, reproduced the full oracle hash, and reported no
fallback, conversion, intermediate device allocation, or decoded-pixel host
round trip. The complete synchronous `read()` boundary included compressed
snapshot preparation, all lane and scratch setup, decode, eight waits, and
cleanup. Five measured calls after one warmup had a 440.804 ms median and a
428.050--458.492 ms range; the process-first call was 464.229 ms.

At the receipt boundary, the shared retained snapshot was 96,062,271 host
bytes. Aggregate device and pinned scratch capacities were capped at 256 MiB
and 16 MiB; observed high-water values were 75,147,264 and 139,264 bytes. The
caller-owned 241,120,800-byte output is additional device memory. These are
codec/accounting facts, not whole-process RSS or whole-context GPU peaks.

For a same-host CPU reference, GDAL 3.8.4 `JP2OpenJPEG` with `ALL_CPUS` and a
1 MiB block cache decoded the identical caller-owned host result in a
874.759 ms median over five calls (865.131--897.750 ms), then required a
separately measured 13.580 ms median host-to-device copy. A 512 MiB GDAL block
cache reduced repeated reads to about 18 ms by retaining decoded blocks, so
that cache-hit result is not presented as a repeated-decode comparison. The
default cugeo-raster decode was 1.98x faster than the low-cache CPU decode, or
2.02x versus CPU decode plus upload.

An explicit 16-lane ordinary call remained exact but took a 1,659.595 ms
median over three calls because this complete boundary also creates and tears
down twice as many decoder owners. An explicit request for 32 lanes failed
preflight: the default 256 MiB aggregate device budget cannot provide the
required 16 MiB per decoder. This confirms why the retained-owner
microbenchmark must not choose the ordinary API default by itself and why
explicit counts fail rather than silently consuming more memory.

## Installed feature wheel

A wheel was built from a fresh generated sdist and installed outside the
source tree. Its `libcugeo_raster.so` used `$ORIGIN`, bundled the same
`libnvjpeg2k.so.0`, and had no GDAL, OpenJPEG, or nvImageCodec dependency.
Installed Python execution reproduced exact d0, the padded native ROI, and d4:

| selection | prepare (ms) | submit (ms) | device / pinned peak (bytes) |
| --- | ---: | ---: | ---: |
| d0 | 29.651247 | 1688.356816 | 9,590,784 / 17,408 |
| native ROI | 27.875240 | 0.850260 | 4,431,872 / 9,044 |
| d4 | 28.285472 | 1668.712795 | 100,729,856 / 8,228 |

The installed test did not retain an enqueue-through-wait wall clock, so that
field remains unknown. It did retain native `host_submission_ns`, preparation,
completion, refreshed scratch, exact pixel hashes, zero fallback/output
allocation, and full-pitch padding evidence.

## Reproduce and validate

Authenticate a local archive first using the command in
[product qualification inputs](product-qualification-inputs.md#sentinel-2-l1c-local-safe-qualification-archive),
then extract only the exact B02 member to an external temporary location.
Neither the 728 MB archive, the JP2 member, nor raw oracle files belong in Git.

```console
python3 scripts/generate_jpeg2000_product_oracles.py --check-contract

CUGEO_RASTER_SENTINEL2_B02=/absolute/T19TCG_20260912T153711_B02.jp2 \
NVJPEG2K_ROOT=/absolute/nvidia/nvjpeg2k \
CARGO_TARGET_DIR=/tmp/cugeo-raster-l1c-target \
tools/test-jpeg2000-direct.sh

CUGEO_RASTER_L1C_SAFE_DIRECTORY=/absolute/S2A_MSIL1C_...T19TCG....SAFE \
tools/test-jpeg2000-feature-wheel.sh
```

The wheel script finds B02 inside the SAFE directory, or takes
`CUGEO_RASTER_SENTINEL2_B02` directly. `NVJPEG2K_ROOT` defaults to the
`.venv` package.

The official Copernicus notice permits redistribution with attribution, but
repository policy deliberately keeps the large archive external. This document
records decoder qualification and the bounded ordinary full-image route; it
does not redistribute the source, claim GDS, qualify arbitrary or misaligned
reduced-resolution ROI, or broaden the documented JPEG2000 profile.

On 2026-09-19 the fresh-sdist isolated-wheel script also exercised the ordinary
full-source bilinear endpoint at half resolution through managed partitions.
The run used base revision `40e83d87d71bf1d4043e08782cf50df9fbf92f70`
plus the uncommitted implementation changes described here; isolation proves
packaging/install behavior, not a clean committed-tree identity.
Its expected pixels were derived from the already GDAL-authenticated discard-0
bytes. The 5,490-square caller-owned pitched result was exact with SHA-256
`5ef61f6673471dd474ec9ea0ed759a2bc5bd1534caac9a11fa2ad9d601532787`;
padding remained poisoned. Receipts reported eight lanes and waits, one shared
96,062,271-byte compressed snapshot, 271,260,900 intermediate device bytes in
16 allocations, zero decoded-pixel host round trip, and no fallback.

Matched complete synchronous endpoint calls, including snapshot preparation,
lane/scratch setup, decode, affine sampling, waits, and cleanup, measured
1,624.201/1,606.978 ms first/repeat with one lane and 439.366/452.856 ms with
eight lanes. The repeat comparison is 3.55x. OS page-cache state was not
controlled, so these are first/repeat process observations rather than a
storage-cold claim. The earlier 440.804 ms figure remains dirty-worktree
native-resolution evidence and is not used for this affine comparison.

## Automatic resolution-selection follow-up

On 2026-09-19 the ordinary half-size request was changed to match GDAL's
JPEG2000 source-resolution expectation. The default `overview_policy="auto"`
selected discard level 1 under GDAL's strict 1.2 oversampling rule. Eight
reduced tile-aligned decoder lanes wrote the 5,490-square caller destination
directly; no affine kernel or intermediate device allocation ran. The output
SHA-256 was
`9084a7b04a827517f45cfba26218ea42a6b97aa715b1f12395d31e09f5b7067c`,
identical to both the retained discard-1 oracle and GDAL's half-size bilinear
request. The receipt reported level 1, source-resolution shape 5,490 by 5,490,
`resampling_executed=false`, eight waits, no fallback, and zero decoded-pixel
host round trip.

The optimized source-tree comparison used the same authenticated input, RTX
6000 Ada, CUDA 13.1 driver stack, GDAL 3.8.4 JP2OpenJPEG, five measured calls
after one warmup, preallocated outputs, a 1 MiB GDAL cache, and uncontrolled
warm OS page cache. The cugeo-raster synchronous boundary measured 303.435 ms
median (300.770--304.231 ms); GDAL's matching selected-resolution boundary
measured 366.593 ms (364.756--371.743 ms), making cugeo-raster 1.21x faster in this
run. The reduced route uses a 512 MiB aggregate device-scratch ceiling because
the retained level-1 qualification observed 350,077,952 bytes high water; the
level-zero default remains 256 MiB.

For comparison, forcing `overview_policy="base"` produced the distinct exact
level-zero affine hash
`5ef61f6673471dd474ec9ea0ed759a2bc5bd1534caac9a11fa2ad9d601532787`.
Eight GPU lanes measured 412.900 ms median. The matching CPU composition—GDAL
full decode plus the 32-thread OpenMP exact affine—measured 773.776 ms on host
and 777.079 ms including H2D, so the exact GPU route was 1.87x/1.88x faster at
those respective boundaries. These two hashes represent different user-visible
operations and are intentionally not presented as one correctness oracle.
