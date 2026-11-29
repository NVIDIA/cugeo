<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Benchmark baselines

The SpatialBench numbers a sweep is judged against. The
[cugeo-geometry-benchmarking skill](../../.agents/skills/cugeo-geometry-benchmarking/SKILL.md)
holds the protocol, the thresholds and the rules for changing this file. A
sweep passes only when every query is within the bar of both baselines, or of
the anchor alone where a scale has no moving baseline:

- **Anchor.** One fixed commit and its numbers. It changes only by an explicit
  user decision, recorded in [Anchor history](#anchor-history).
- **Moving baseline.** The last accepted sweep per scale and scope. Each
  passing sweep replaces its rows; on the GB10 sweep host the newest
  compatible, baseline-eligible attempt is the moving baseline instead
  ([Moving baseline](#moving-baseline)).

Each set of numbers holds only for its identity: GPU, driver, RAPIDS stack,
input digest, answer set, scope and protocol. An anchor sweep's attempts are
retained outside the repository; a workstation attempt under the main
checkout's `build/`. This file names each by its attempt name and the
SHA-256 of its `receipt.json` or `run.json`.

## Anchor

Baseline `gb10-sweep`, attempts
`spatialbench-sweep-2026-11-02/attempt-1` (receipt SHA-256
`1957f0a18bceb193feeee96bfa77188375a2023794ac2c3e5359b929b87a41e6`) and
`spatialbench-sweep-2026-11-02/attempt-2` (receipt SHA-256
`2ba07592f25bc6ce586879d1bc0cfaceeebbf4f2464ce0c38ec3f91a43e8bc77`), measured
2026-11-02 on the GB10 sweep host.

| Identity | Value |
| --- | --- |
| GPU | NVIDIA GB10, compute capability 12.1, driver 580.178.04, memory shared between CPU and GPU |
| Host | aarch64 |
| Stack | RAPIDS 26.10 prefix, nvcc 13.4, built for sm_121 |
| Input | SpatialBench v0.1.0 SF10 and SF100 on the host |
| Answers | SF100: the independent oracle, all 12 match in every run. SF10: unchecked, no cached reference |

### SF10 and SF100, sx-query on the GB10

One fresh `sx-query` process per query and run, `e2e_ms` from
`SCUDF_QUERY_PROFILE=1`. Six warm runs per scale: two in attempt-1 after its
warm-up run, four (ABAB of the anchor against itself) in attempt-2 after its
warm-up run. Spread is (max - min) / median over the six.

| SF10 | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 | Q11 | Q12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Median ms | 1187 | 705 | 845 | 2052 | 1963 | 1861 | 1416 | 800 | 444 | 3404 | 2871 | 1016 |
| Spread | 89.3% | 6.2% | 3.6% | 4.0% | 2.2% | 4.9% | 2.8% | 6.0% | 4.0% | 29.9% | 13.9% | 2.3% |

| SF100 | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 | Q11 | Q12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Median ms | 3747 | 2981 | 4621 | 8646 | 16873 | 7612 | 11482 | 3992 | 444 | 9451 | 12932 | 5973 |
| Spread | 2.8% | 3.7% | 5.3% | 2.2% | 5.7% | 18.1% | 5.8% | 3.4% | 5.4% | 5.0% | 2.5% | 1.9% |

These spreads set the per-query rows of the benchmarking skill's
Thresholds: the 3% sample-spread limit, the 6% limit with ABABAB runs, and
the queries held at `rerun`.

The first anchor sf100-exit does not run on that host: its tree has no
`cugeo-geometry/` directory, so the sweep cannot build it, and no change from
it to this anchor is measured.

## Anchor history

| Anchor | From | Reason |
| --- | --- | --- |
| `sf100-exit` | 2026-10-06 | First anchor: the SF100 exit, all twelve queries matching the independent oracle on a quiet GPU |
| `gb10-sweep` | 2026-11-02 | The sweep moves to a GB10 host that interactive work does not share; main at its first sweep there |

### sf100-exit, RTX 6000 Ada

Baseline `sf100-exit`, attempt
`spatialbench-sf100-exit/attempt-1`, measured 2026-10-06.

| Identity | Value |
| --- | --- |
| GPU | NVIDIA RTX 6000 Ada Generation, sm_89, 49140 MiB, driver 580.126.16 |
| Host | Intel Core i9-14900K, 32 logical CPUs, 125 GiB |
| Stack | libcudf 26.12.0 patched (`strict_temporary_routing=ON`), RMM 26.12.0, CCCL 3.6.0, nvcc 13.1 |
| Native library | `libspatial_cudf.so.0.1.0` SHA-256 `c05d40f4a845c25abde1bf45d89b29af99873d71c29d47e01c5c8b7ea264c483`; build identity `39956106280af9342490fdd2ab3a3ac71d8f6d15df51f47788379c173e962f02` |
| Scope | One in-process Python SQL call from registered Parquet sources to a materialized host result |
| Input | SpatialBench v0.1.0 SF100, footer content digest `4d464d96b40ad9f1040fdac172b8349fb19b77ac1567a982105ac9a62ac09617` |
| Answers | SF100 independent oracle (SedonaDB 0.4.0; DuckDB 1.5.5 for Q5); all 12 pass |

#### SF100, Python SQL

One in-process Python SQL call from registered Parquet sources to a materialized
host result, with 1 warm-up and 5 samples, one round, `SCUDF_QUERY_PROFILE` unset.
The timing record SHA-256 is
`043963c3c903b88f4f83fec30ba8318f65a0291f8da2f7ba06d712ec9a8a5a06`.

| Query | Median ms | Spread |
| --- | ---: | ---: |
| Q1 | 2562.0 | 0.9% |
| Q2 | 1718.5 | 0.5% |
| Q3 | 3027.2 | 0.4% |
| Q4 | 3653.6 | 0.3% |
| Q5 | 6599.5 | 0.2% |
| Q6 | 4276.6 | 0.4% |
| Q7 | 4785.2 | 0.4% |
| Q8 | 2707.7 | 0.9% |
| Q9 | 32.6 | 4.7% |
| Q10 | 5029.8 | 0.4% |
| Q11 | 7398.6 | 0.3% |
| Q12 | 3049.7 | 0.4% |

#### SF100, sx-query

One fresh process per run, 1 warm-up and 3 warm runs, `e2e_ms` from
`SCUDF_QUERY_PROFILE=1`. Record `sx-query/rep1-vs-bars.tsv`, SHA-256
`3c185e287ad163712404396fe2a6e85ed668a5227a8d0a3fbfffd3fdcef07063`.

| Query | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 | Q11 | Q12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Median ms | 2752 | 1923 | 3226 | 3533 | 6395 | 4267 | 4978 | 2913 | 227 | 4913 | 7258 | 3261 |

#### SF1 and SF10

No numbers at this anchor.

## Moving baseline

Ratio is the median divided by the anchor median timed in the same window;
Δmoving compares ratios.

On the GB10 sweep host, the moving baseline of a scale is the newest sweep
attempt of the same host, anchor and configuration (GPU and driver, toolchain,
RAPIDS stack, input, answer set and protocol) whose scale is
baseline-eligible, with its ratios from the attempt's receipt. An attempt of
another configuration is reported as incompatible only when no compatible
eligible attempt exists. No sweep run records a content digest of the input
files, so no scale is baseline-eligible yet and the GB10 rows below stay None.

| Scale | Scope | Attempt | Baseline | Note |
| --- | --- | --- | --- | --- |
| SF100 | sx-query, GB10 | None | | No sweep has passed: in attempt-2, which times the anchor against itself under a 3% spread limit for every query, each query over it is `rerun`. Q6 is held: it reads `rerun (held)` and is left out of the scale's verdict, so the scale passes when every other query passes and every answer matches |
| SF10 | sx-query, GB10 | None | | No scale passes while its answers are unchecked: the reference cache holds no SF10 reference. Q1, Q10 and Q11 are held, read `rerun (held)` and are left out of the scale's verdict |

Rows judged against the first anchor, `sf100-exit`, on the RTX 6000 Ada:

| Scale | Scope | Attempt | Baseline | Note |
| --- | --- | --- | --- | --- |
| SF100 | Python SQL | `spatialbench-sf100-exit/attempt-1` | `sf100-exit` | The anchor run itself: medians as in [Anchor](#sf100-python-sql), every ratio 1.000 |
| SF100 | sx-query | `spatialbench-sf100-exit/attempt-1` | `sf100-exit` | The anchor run itself |
| SF10 | Python SQL | None | | The first passing sweep sets it |
| SF1 | Python SQL | None | | The first passing sweep sets it |

A sweep that sets or replaces a row lists, per query: median ms, spread,
ratio to the in-window anchor, and any drift the user accepted.
