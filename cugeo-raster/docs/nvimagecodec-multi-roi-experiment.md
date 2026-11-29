<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# nvImageCodec multi-ROI experiment

This is the qualification contract for cugeo-raster's crate-private
nvImageCodec path. It is an experimental implementation, not a public batch
API, a scheduler-admission primitive, or an automatic alternative to nvTIFF or
native TIFF reads.

## Experiment contract

One prepared owner retains the native TIFF `Dataset`, one nvImageCodec 0.9
instance and decoder, the base codestream, the exact nvTIFF extension object,
its loaded DSO, the preparation CUDA context, and one caller-supplied
non-default stream. Each execution:

- accepts a nonempty ordered request array with unique request IDs;
- targets native image zero/base IFD only, with native TIFF metadata remaining
  authoritative;
- accepts unchanged contiguous UInt16 C3 source samples only;
- requires disjoint caller-owned tight or pitched BIP CUDA destinations in the
  preparation context, and allocates no destinations;
- preflights the complete request array before creating a child codestream or
  submitting decode work;
- creates and retains N ROI sub-codestreams and N image wrappers;
- requests `GPU_ONLY`, `SAMPLEFORMAT_I_UNCHANGED`,
  `COLORSPEC_UNCHANGED`, `apply_exif_orientation=0`, `skip_pre_sync=0`, one
  CPU executor thread, and `:num_cuda_streams=1`;
- performs exactly one support probe and one batch decode call, without
  splitting, conversion, retry, fallback, or destination allocation; and
- retains every child owner, future, CUDA event, destination borrow, prepared
  owner, context, and stream until successful close or fail-closed destruction.

The private enqueue is deliberately host-synchronous: after the one decode
call returns a future, it waits for that future's host work before recording
the CUDA event on the caller stream. Host work can enqueue device work, so only
an event recorded after future readiness is the complete device boundary.
Query is a nonblocking query of that post-future event and does not inspect the
future. Wait observes the event and then obtains ordered final processing
statuses from the already-ready future. Close is fallible and retains the
handle and borrows when the owning context is absent or device completion
cannot be proven. Implicit destruction drains the post-future event before
destroying child owners; it aborts rather than return control if safe cleanup
cannot be proven.

The normalized per-request status vocabulary matches the generic device-read
contract: `pending`, `submitted`, `completed`, `cancelled-before-submit`,
`unsupported`, `batch-incompatible`, `capacity-exhausted`, `would-block`,
`backend-rejected`, and `decode-failed`. nvImageCodec's support and final
processing statuses remain separate raw fields. This private no-split lane
normally transitions from `submitted` to `completed` or `decode-failed`; the
other values preserve compatibility with the shared contract. If the
caller-stream event completes but the future-status query fails,
`device_complete` remains true, `processing_status_observation` becomes
`unavailable`, and requests stay `submitted`; the adapter does not invent
per-request success or failure.

## Exact extension and memory boundary

Automatic extension discovery is disabled only for this private path. The
adapter resolves and loads exactly `libnvtiff_ext.so.0.9.0`, validates the
descriptor ID `nvtiff_extension`, descriptor/API versions against the build
headers, retains the DSO through decoder destruction, and reports the canonical
loaded path and SHA-256. Public scalar nvImageCodec calls keep their existing
default or caller-path discovery behavior.

The nvTIFF capped allocator is deliberately not reused. nvImageCodec invokes
extension allocators using a codec-internal CUDA stream that its public API
does not expose for retention or validation. The receipt therefore reports:

```text
allocator=nvimagecodec-default
bounded_allocator_reused=false
bounded_allocator_reuse_reason=codec-internal-stream-not-exposed
foreign_device_bytes_known=false
foreign_pinned_bytes_known=false
allocator_bypass_count_known=false
cugeo_raster_output_allocation_calls=0
```

`logical_output_bytes` is logical pixel payload,
`addressed_output_bytes` includes row pitch through the last sample, and
`caller_output_capacity_bytes` is the sum of caller-declared allocation
capacities. None is a measurement of opaque codec scratch, storage reads, H2D
staging, pageable heap use, or physical CUDA-pool reservation.
The common `storage_read_bytes`, `h2d_bytes`, `d2h_bytes`, and `d2d_bytes`
fields are zero-valued placeholders with their corresponding `*_known` flags
false; no unknown foreign activity is mislabeled as zero.

## Timing and evidence boundary

`host_submission_time_ns` intentionally records this backend's broader
synchronous boundary: host entry through Rust whole-array validation, the
upstream support probe, the one decode call, future host completion,
caller-stream event record, and execution/receipt construction. It is not
comparable to a submit-only nvTIFF measurement. It excludes query, device
completion wait, correctness copies, and oracle work.
`plan_construction_time_ns` covers current-context capture plus native TIFF
open/metadata validation. `backend_prepare_time_ns` covers exact-extension
identity, base-codestream validation, and decoder preparation.
`enqueue_to_wait_time_ns` starts after the successful synchronous submission
boundary, is populated only after wait returns, and includes caller delay plus
the remaining post-submit device wait. Support-probe and CUDA device duration
remain explicitly unknown because the current adapter does not place separate
timing instrumentation around those stages. These fields are diagnostics, not
a performance qualification. Device-complete is a correctness/lifecycle
observation; the current event has timing disabled and makes no device-duration
claim.

Run the focused rail with an explicit runtime root:

```console
NVIMGCODEC_ROOT=/path/to/nvidia/nvimgcodec \
  tools/test-nvimagecodec-multi-roi.sh --smoke

NVIMGCODEC_ROOT=/path/to/nvidia/nvimgcodec \
  tools/test-nvimagecodec-multi-roi.sh --qualification
```

The smoke case covers exact extension rejection/identity, eight mixed ROIs,
ordered support/final status, busy rejection, prepared reuse, whole-array
atomic preflight, pitched padding, native TIFF and external GDAL equality, and
the unchanged public scalar discovery contract. The qualification case adds
64 deterministic 128-square ROIs, 64 deterministic 512-square ROIs, duplicate
and edge source windows, varied row pitches, exact byte fingerprints, and
release-before-wait. That teardown test requires the caller stream to report
quiescence immediately after destruction and before its D2H correctness copy;
no later explicit stream synchronization can hide early owner cleanup. `--all`
also runs the upstream scheduler A/B reproducer.

Compilation is separate from runtime. Every command that can enter
nvImageCodec is wrapped in a hard external GNU `timeout`; timeout is a failure,
never a skip or pass. Receipts printed with `--nocapture` are revision- and
machine-specific evidence and must record the repository/Cargo-lock, fixture,
extension, CUDA, driver, GPU, and toolchain identity before use in a benchmark
decision.

## Why the path is crate-private

The path has no public C or Python surface and no scheduler admission
because:

- nvImageCodec 0.9 stalls in the reproduced shared-stream post-sync path with
  two CPU executor threads while the bounded one-thread configuration
  completes;
- opaque codec device, pinned, pageable-host, transfer, and storage-I/O use is
  not bounded or attributable through the public API;
- the nvTIFF allocator cannot safely be attached to nvImageCodec's hidden
  callback stream; and
- only the named UInt16 C3 TIFF fixture/runtime lanes have exact evidence.

No successful scalar or multi-ROI fixture run widens that boundary.
