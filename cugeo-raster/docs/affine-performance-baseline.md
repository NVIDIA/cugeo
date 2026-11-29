<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Affine CUDA performance baseline

AF1 (the name its runner's environment variables and output paths use) is a
reproducible, stage-separated baseline for the owned CUDA affine sampler. It
measures; it selects no route. A packet may claim measurements only after exact
pixels, status, validity, padding, unused validity bits, and the selected route
pass.

## Workload

The controller runs 64-, 256-, 512-, 2048-, and 4096-square UInt16 nearest
outputs for C1, C3, and C4. Every size/band cell has a generic lane:

- `general-strided` C1, pitched BIL C3, and pitched BSQ C4; and
- C3/C4 additionally have a pitched-BIP
  `cuda-u16-bip-pixel-double` lane.

The public authoritative layout classifier maps every one-band view to
`generic-direct` because BIP, BIL, and BSQ are physically indistinguishable at
C1. The native restricted predicate requires an attested `bip-direct` route
and C3 or C4, so AF1 deliberately has no C1 pixel-double lane.

The source recipe is `value = (logical_index * 17 + 23) % 65521`. The frozen
destination-to-source transform is `[0.375, 1, 0, 0.375, 0, 1]`: nearest
sampling has an exact identity oracle but cannot use the identity-copy route.
The work unit is one output pixel. The sampler reads one UInt16 value per band,
writes the same, writes one status byte, and updates one LSB-first validity
bit. Source and destination are caller-owned pitched allocations; the caller
also owns status, validity, the explicit non-default stream, and every
completion lifetime. Allocation and setup transfers are outside warm timing.
The packet hashes the generator and records this recipe as first-party
Apache-2.0 provenance. Each measured lane independently fingerprints logical
source pixels as well as output pixels, status, and validity.

AF1 does not relabel or convert layouts to create eligibility. A route receipt
must report zero conversion, zero cugeo-raster-owned payload allocation, zero
timed transfer, and the requested backend. No fallback is accepted.

## Timing boundaries

The typed packet keeps these boundaries distinct:

| Stage | Clock | Boundary |
| --- | --- | --- |
| plan | host monotonic | one fresh `cugeo_raster_plan_create` |
| prepare | host monotonic | one fresh `cugeo_raster_prepare_cuda` |
| grid generation | fused | pixel-center affine evaluation in the sampler kernel |
| submission | host monotonic | public enqueue, including Rust validation/route binding and native submission |
| sampling/status/validity | caller-stream CUDA events | interval bracketing public enqueue: all shipping affine kernels and optional validity pack, plus any device-idle submission gap after the start event |
| device completion | host monotonic | successful wait on the owned completion event |
| caller wall | host monotonic | public enqueue through successful wait |

Affine does not materialize a coordinate grid. Coordinate evaluation is fused
with sampling; status is written by that kernel, and the restricted backend
uses a second pack kernel when destination validity is requested. The packet
therefore labels these stages as fused instead of inventing isolated times.
The recorded launch count makes the distinction visible. Nsight kernel
durations are required before attributing event-interval time to device work;
the event interval is not mislabelled as pure kernel duration for small lanes.

Cold plan and prepare use at least five fresh owners. Warm results use at least
five unreported warmups and 30 samples in each of two run groups. Every stage
reports median, p10, p90, median absolute deviation, and sample count. A packet
is not a portable comparison unless its revision, dirty-source hash, Cargo
lock hash, benchmark-source hash, release profile, features, compiled SM,
host/GPU/toolchain identity, workload, clock/power state, and boundaries match.
The runner resolves and hashes the actual `CUDACXX`/`nvcc` executable and the
compiled benchmark engine. Device availability and selection come from the
engine's CUDA Runtime probe, not `nvidia-smi`; the selected ordinal, UUID,
model, driver compatibility version, and CUDA Runtime version must agree in
every measured lane.

Memory evidence reports caller allocation count/capacity, planned and observed
peak live caller bytes, cugeo-raster-owned payload bytes, and unknown CUDA Runtime
event/context metadata separately. It also reports setup H2D and validation
D2H byte totals as explicitly excluded work; timed transfer counters must
remain zero.

## Running

Compile the engine without claiming runtime evidence:

```bash
CUDA_HOME=/usr/local/cuda-13.1 \
CUDACXX=/usr/local/cuda-13.1/bin/nvcc \
CUGEO_RASTER_CUDA_ARCH=89 \
benchmarks/run_affine_baseline.sh --compile-only
```

Run the complete matrix on an otherwise idle visible GPU:

```bash
CUDA_HOME=/usr/local/cuda-13.1 \
CUDACXX=/usr/local/cuda-13.1/bin/nvcc \
CUGEO_RASTER_CUDA_ARCH=89 \
CUGEO_RASTER_AF1_DEVICE_ORDINAL=0 \
CUGEO_RASTER_AF1_OUTPUT=.local-evidence/af1/run-1.json \
benchmarks/run_affine_baseline.sh
```

Repeat as `run-2.json` without changing the environment. The JSON is validated
against `affine-baseline-packet.schema.json`. `.local-evidence/` remains
ignored because machine observations are not repository truth. If the device
is hidden, the Python controller writes a complete `no-device` matrix with no
samples or performance claims.

Check that the packets have identical revision, source, compiler, stripped
benchmark executable, CUDA runtime/device, stable environment, workload,
correctness, route, and resource identities, and that every device-interval
and caller-wall median agrees within 10%:

```bash
python3 benchmarks/benchmark_affine_baseline.py \
  --compare .local-evidence/af1/run-1.json .local-evidence/af1/run-2.json \
  --output .local-evidence/af1/agreement.json
```

The emitted `cugeo.raster.affine-repeat-agreement/v1` receipt is validated against
the closed Draft 2020-12 `affine-repeat-agreement.schema.json` contract and
identifies both that schema and the checker source by SHA-256.

The full environment observation still retains dynamic CPU scaling and free
storage values; the comparison hash intentionally excludes those changing
fields. The selected CUDA Runtime device identity remains authoritative.

The packet carries exact `nsys` and `ncu` command arrays. Replace `ENGINE` with
the compiled engine path and capture only the representative 4096-square C4
generic/specialized sustained lanes and the 64-square C3 launch-dominated lane.
Write traces under ignored `artifacts/af1/`. Requested evidence is global-load
efficiency, source locality, branch divergence, registers, occupancy, achieved
bandwidth, launch count, and synchronization gaps.
