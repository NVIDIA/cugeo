---
name: performance-baselining
description: Use when benchmarking cugeo-proj, comparing PROJ or RAPIDS cuProj, updating performance evidence, or deciding whether an optimization is real.
---

# Performance baselining for cugeo-proj

Treat timings as versioned evidence. Rerun the changed implementation. Reuse an
unchanged comparator only when its identity and correctness fingerprint still
match; say explicitly when a number was reused.

## Identity packet

Record:

- cugeo-proj source and generated CUDA source digest;
- comparator version, commit, artifact, precision, and math mode;
- GPU, compute capability, driver, toolkit, compiler flags, host, and power or
  clock controls when known;
- operation, direction, zone/hemisphere, corpus construction and digest, count,
  dtype, layout, validity mix, and expected output fingerprint;
- warmups, sample count, statistic, stream, and timed boundary;
- whether planning, compilation, allocation, transfers, synchronization, and
  result materialization are included.

## Measurement rules

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")
- Verify every implementation against the oracle before timing it.
- Never loosen the numerical tolerance to make a timing result eligible.
- Time device-resident steady-state execution with preallocated outputs as its
  own measurement. Report preparation, transfers, and end-to-end latency as
  separate measurements when relevant.
- Use CUDA events on the same stream as the work. Warm all implementations and
  alternate their order to reduce clock and thermal bias.
- Report raw milliseconds and points/second for forward and inverse. Include
  representative input and the branch-heavy adversarial corpus.
- Use enough paired samples to resolve the claimed effect. For the current
  sub-millisecond million-row UTM kernel, use at least 20 paired warmups and the
  median of at least 102 paired samples. The retained count must be even so
  complementary launch orders are represented equally. Qualification requires
  both the median ratio and the ratio of the two marginal p97.5 timings to be at
  or below the accepted regression threshold for every executable comparator
  case. Retain paired-sample ratios as a noise diagnostic rather than a strict
  gate input.
- When a single launch is too short for stable CUDA-event resolution, use the
  same calibrated repeat count for both implementations. Record aggregate and
  normalized raw samples, the repeat count, and measured calibration chunk
  intervals. Increase the shared power-of-two repeat until the faster
  implementation's median chunk reaches the declared target; fail rather than
  publish unresolved timings at the bounded maximum. Retain every attempted
  repeat and interval so the release gate can reconstruct the selection and
  verify calibration and normalization before recomputing ratios.
- Do not compare GPU kernel time with CPU PROJ wall time as if they had equal
  residency costs. State the boundary next to each result.

Persist accepted local GPU measurements in `evidence/`, including comparator
identity alongside the measurement. Keep scratch scripts and downloaded or
generated comparator material under ignored `.baselines/` unless a reviewed,
reproducible benchmark is deliberately added to the repository.
