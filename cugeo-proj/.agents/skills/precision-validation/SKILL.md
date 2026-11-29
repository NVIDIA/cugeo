---
name: precision-validation
description: Use when changing projection mathematics, CUDA math flags, domain handling, tolerances, or numerical tests in cugeo-proj. Enforces the fp64 one-micrometre contract with independent hard-case evidence.
---

# Precision validation for cugeo-proj

This skill extends [cugeo-test-writing](../../../../.agents/skills/cugeo-test-writing/SKILL.md);
load both.

Every registered operation stores and computes fp64 and allows at most
`1e-6` metres horizontal error for every expected-success row, except fixed
WGS84 UTM forward rows beyond `1e8` metres of northing (see
[coordinate acceptance](../../../docs/operations.md#coordinate-acceptance-and-numerical-agreement)).
Do not replace
this maximum with a mean, percentile, or round-trip-only result.

## Validation method

- **Every line of code is a line of maintenance.**
  ([AGENTS.md](../../../../AGENTS.md#architecture-rules), "Keep it simple")

1. Read the operation and numerical-domain definitions in
   `registry/operations.json` and `docs/architecture.md`.
2. Use the selected host PROJ operation as the independent oracle. Record its
   version and pipeline identity. Round trip is an invariant check, not an
   independent oracle.
3. Cover all 60 zones, both hemispheres, both directions, zone corners,
   antimeridian representations, equator, latitude limits, adjacent floating
   values on each boundary, signed zero, subnormals, non-finite values, huge
   finite values, inverse guards, and mixed row statuses.
4. For projected outputs, compute horizontal error in metres. For inverse
   outputs, evaluate the geographic discrepancy in metres with an independent
   geodetic or projected comparison; do not treat degree error as metre error.
5. Require exact status and validity classification separately from coordinate
   tolerance. Failed rows must produce the contracted status, validity bit, and
   quiet NaNs.
6. Run the same cases through strided, sliced, AoS, exact in-place, non-default
   stream, graph replay, and Arrow Device paths where applicable.

Changing an approximation order, transcendental formulation, compiler math
flag, FMA policy, or boundary snap requires a new artifact digest and fresh
oracle evidence. Never loosen tolerance to admit a regression without changing
the canonical contract and explaining the consumer impact.
