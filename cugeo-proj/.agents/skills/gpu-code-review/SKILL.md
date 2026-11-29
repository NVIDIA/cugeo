---
name: gpu-code-review
description: Use when reviewing cugeo-proj GPU kernel, dispatch, buffer, stream, graph, Arrow Device, or evidence changes. Applies a contract-first CUDA correctness and performance review.
---

# GPU code review for cugeo-proj

This skill extends [cugeo-code-review](../../../../.agents/skills/cugeo-code-review/SKILL.md);
load both.

## Deep-path and standard examples

Paths are relative to `cugeo-proj/`.

- **Wrong results:** the projection kernels (`kernels/cuda/utm.cu`,
  `kernels/cuda/projections/`, `kernels/cuda/operations/`), operation
  lowering (`src/lowering/`) and CRS resolution (`src/resolution/`).
- **Standard:** device memory and launch plumbing (`src/cuda/memory.rs`,
  `src/cuda/launch.rs`), `src/qualification_telemetry.rs`, tests, evidence
  records, and code moved without a behavior change.

## Review passes

Review the actual diff and its canonical contract. For each pass, report
`CLEAN`, `BLOCKING`, or `UNTESTED`, with file and line evidence.

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

1. **Operation and precision:** explicit CRS/zone/direction, fp64 behavior,
   one-micrometre oracle gate, domain edges, longitude normalization, finite
   handling, and no silent fallback.
2. **Buffers and results:** extent/offset/stride validation, overflow safety,
   input loads before in-place stores, allowed aliasing only, output validity,
   row status, NaNs, sliced bitmaps, zero rows, and mixed failures.
3. **CUDA lifecycle:** current context and pointer-context checks, supplied
   stream propagation, no hot-path allocation/copy/compile/sync, capture-safe
   enqueue, event behavior, execution ownership, and workspace exclusivity.
4. **Kernel efficiency:** one point per thread, sufficient grid coverage,
   coalesced common layout, fused stages, no unnecessary barriers, reused
   transcendental values, bounded loops, and measured rather than assumed
   specialization.
5. **Compiled resources:** compare registers, stack, spills, shared memory,
   occupancy, and code size with the prior artifact. Explain why a change is
   acceptable instead of enforcing a generic register threshold.
6. **Evidence and attribution:** independent PROJ oracle, adversarial categories,
   honest executed lanes, comparable benchmark boundaries, regenerated
   manifests/digests, file-level import records, notices, and licenses.

Missing GPU hardware is `UNTESTED`, never `CLEAN`. A generated case list is not
an independent oracle. Comparator agreement is not sufficient when algorithms
share lineage.

End with a verdict and list only concrete blocking findings, material risks,
and tests that remain unexecuted.
