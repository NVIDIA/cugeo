<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Temporal-composite analytic fixtures

These files are original, deterministic synthetic test data created for
cugeo-raster's temporal composite tests. They contain no third-party imagery or
code and are distributed under cugeo-raster's Apache-2.0 license. They were
generated offline on 2026-09-12 by enumerating the rows shown in the CSV files;
there is no random seed and no network input.

The input and expected-output files are deliberately separate. Expected rows
were calculated from the formulas below, then the Rust oracle test independently
recomputes them from the input rows. CSV comment lines begin with `#`.

## Frozen fixture semantics

- Scene `ordinal` is the declared ingestion order. Invalid observations are
  ignored before inspecting any value or key.
- A valid observation with a non-finite required Float32 value or selection key
  causes a terminal per-pixel numerical failure. Later observations cannot
  recover the pixel or increment its count. Invalid rows that happen to contain
  NaN or infinity are not numerical failures because their numeric fields are
  never inspected.
- Status codes are `0` valid, `1` no observations, and `2` reducer numerical
  failure. Invalid output is filled in every band (`65535` for UInt16 and the
  canonical quiet-NaN bits `7fc00000` for Float32), with no provenance.
- First/last use scene order. Per-band min/max compare each band independently.
  Selection reducers copy every imagery band from one observation.
- Quality argmin ties use earliest timestamp then lowest ordinal. Quality
  argmax and maximum-index ties use latest timestamp then lowest ordinal.
  Lexicographic best uses lower QA class, higher score, lower view metric,
  latest timestamp, then lower ordinal. Stable IDs are output provenance, not a
  substitute for the declared ordinal.
- IEEE `-0.0` and `+0.0` compare equal. A selection update never replaces an
  existing winner merely because the zero sign differs.
- Integer sum uses checked `u64`, count uses checked `u32`, Float32 inputs and
  Welford moments accumulate in binary64, and population variance is `M2/count`.
  A non-finite moment state or checked overflow is numerical failure. A single
  observation has zero variance. Integer finalization clamps and rounds
  ties-to-even.
- Exact quantile uses the lower observed scalar order statistic at
  `floor(q * (count - 1))`. Equal scalar values retain observation order.
  cugeo-raster's first implementation is single-band and does not publish scene
  provenance for quantiles. The legacy multiband CSV rows remain independent
  formula fixtures only; they are not a claimed cugeo-raster API lane.
- Medoid pass 1 computes the per-band binary64 mean. Pass 2 minimizes unscaled
  squared Euclidean distance over the complete observation, with lowest
  ordinal winning an exact distance tie.
- `u16_multiband.csv` is a 3-by-2, three-band raster evaluated in 2-by-2 tiles,
  intentionally producing a one-column partial final tile.
  Pixel 5 is all-invalid. `f32_edges.csv` preserves NaN payloads, infinities,
  and signed zero as eight-digit IEEE-754 hexadecimal bit patterns.
- `overflow_expected.csv` contains synthetic accumulator-state transitions,
  not a claim that billions of scene rows were materialized.

The `count` expectation repeats the scalar count in all three band columns only
to retain the common CSV schema. Min/max provenance is intentionally omitted
from the UInt16 band expectations because extrema may come from different
scenes by band.

## SHA-256 identity

Hashes cover exact file bytes, including comments and line endings:

| File | SHA-256 |
| --- | --- |
| `f32_edges.csv` | `169868ca128ce653cbb2bab75ea3d15afb0da9373245684363feaf33f34b0ac4` |
| `f32_expected.csv` | `a160d12aa4a27493f4973eeffaa248c7595311a6509fb15ea8ffdf3865d4cb34` |
| `overflow_expected.csv` | `3462d80f3a7bcc43af23804b8fd130924a773cf6cfb8bb67ac3a1d2681da0efb` |
| `u16_band_expected.csv` | `ddf6efcd486f21853a9881d684c016c4e7befd6591b5554d76d60229e27a6b50` |
| `u16_moments_expected.csv` | `744c39fb050be11e61a34ec2d0231f8e5d6b2f719954882a5bfc5e243233ec24` |
| `u16_multiband.csv` | `fd5f6da9657ed9e251f7a132ec29adf11376b8ab4d154ab2d4ab9d47dbcb5f37` |
| `u16_selection_expected.csv` | `a954f81e5ce2947dbc872420b879204e6b2f9e34ddd5a66789b01ec4e891da29` |
| `u8_conversion.csv` | `9cd2031d74dbdb6bd7bc2d46ca008ff77805ff688c65831bec8f6fb4f27b29b6` |
