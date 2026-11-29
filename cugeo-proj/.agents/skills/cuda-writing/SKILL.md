---
name: cuda-writing
description: Use when writing or changing cugeo-proj CUDA kernels, CUDA dispatch, device buffers, streams, graph capture, or completion handling. Preserves the native ABI and numerical contract while applying measured CUDA practices.
---

# CUDA writing for cugeo-proj

Read `docs/architecture.md`, `include/cugeo/proj/proj.h`, the operation entry in
`registry/operations.json`, and the affected CUDA and Rust dispatch code before
editing. Treat the operation contract, independent oracle, failure cases,
benchmark evidence, and source attribution as one change.

## Preserve the execution contract

- Keep CRS and direction selection explicit. A kernel never infers a UTM zone.
- Keep storage and computation fp64 unless the canonical operation contract is
  changed with new evidence. The current horizontal error limit is 1 micrometre,
  with the UTM exception in
  [coordinate acceptance](../../../docs/operations.md#coordinate-acceptance-and-numerical-agreement).
- Enqueue on the caller's stream without allocation, coordinate transfer,
  compilation, filesystem access, network access, or host synchronization.
- Preserve context checks, graph capture, asynchronous completion, workspace
  exclusivity, and borrowed-resource lifetimes.
- Preserve checked offsets, positive strides, SoA and AoS layouts, exact
  in-place execution, validity bits, row statuses, and quiet-NaN failed outputs.
- Select CUDA kernels by the operation's requirements and hardware. Preserve
  the selected operation and its contract; do not silently substitute another
  operation or fall back to the CPU.

## Kernel shape

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")
- Prefer one fused launch with one thread per coordinate pair.
- Load both ordinates before either output write so exact in-place execution is
  safe. Keep the generic descriptor path unless every supported layout remains
  covered elsewhere.
- Use paired transcendental operations such as `sincos` when both values are
  needed. Reuse computed terms and use fixed-bound unrolling where measurement
  supports it.
- Keep precise division and square root. CUDA FMA contraction is allowed by the
  numerical contract.
- Add `__restrict__`, `__launch_bounds__`, constant-memory moves, or specialized
  layouts only after an A/B benchmark shows a stable gain and alias rules prove
  the optimization sound.

The current `sm_89` UTM kernel compiles at 36 registers, a 40-byte stack, no
shared memory, and no reported spills. A 256-thread block reaches full thread
occupancy there. Reinspect the compiled artifact after meaningful changes;
these observations are evidence for one build, not permanent requirements.

## Required validation

Run formatting, linting, host tests, generated-file checks, Python tests, and
native tests from `CONTRIBUTING.md`. For a CUDA-capable lane, also run
`tools/test-gpu.sh` and Compute Sanitizer. Inspect resource usage with
`cuobjdump --dump-resource-usage` or equivalent compiler output. Record an
unavailable GPU lane as untested.

Update the CUDA manifest, local evidence, import digest, notices, and
attribution when source or adopted upstream material changes. Never describe a
build or skipped GPU test as numerical qualification.
