---
name: cuda-optimizer
description: Use when optimizing an existing cugeo-proj CUDA kernel or dispatch path. Requires correctness-preserving, interleaved A/B measurements and compiled-resource evidence before retaining complexity.
---

# CUDA optimization for cugeo-proj

Optimize only a path that has a passing independent oracle. Read the whole
kernel, its host dispatch, `docs/architecture.md`, current qualification
evidence, and comparator identity before proposing a rewrite.

## Procedure

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

1. Define the exact workload: operation, direction, zone, valid/invalid mix,
   count, layout, residency, stream, allocation policy, and measurement
   boundary. Include representative and adversarial corpora.
2. Capture the current source/artifact identity and measure it before editing.
3. Inspect host-device transfers, allocations, synchronization, launch count,
   memory layout, branches, transcendental calls, registers, stack, spills,
   shared memory, occupancy, and instruction mix.
4. State one bottleneck hypothesis and make the smallest change that tests it.
5. Re-run the complete correctness gate before comparing speed.
6. Alternate candidate and baseline order on the same warmed device and stream.
   Use CUDA events around enqueue only, at least 20 warmup pairs, and the median
   of at least 102 paired samples for sub-millisecond kernels. Retain an even
   sample count so complementary launch orders are represented equally.
7. Retain added paths only when the gain exceeds run-to-run noise on the target
   corpus and resource use, correctness, layouts, and lifecycle semantics remain
   acceptable. Remove experiments that merely tie.

## Likely high-value checks

- Device-to-host-to-device round trips, allocations, or synchronization in the
  hot path are first-priority defects.
- Preserve the fused coordinate pipeline and coalesced SoA behavior.
- Check whether repeated fp64 transcendental work can be algebraically reduced
  without loosening the oracle gate.
- Treat launch bounds and occupancy as hypotheses. Higher occupancy does not
  automatically mean higher throughput.
- A contiguous pointer specialization must prove disjointness and a meaningful
  benefit; runtime stride branches can disappear through compiler optimization.
- Measure small batches as well as one million points when launch overhead or
  preparation amortization matters.

Compare cugeo-proj with RAPIDS cuProj only for matching operation, precision, data
residency, preparation state, and output contract. Report host PROJ separately
because its residency and execution model differ.
