<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Preparation assessment after cooperative recognition

No untested route currently has measured support for enough complete-call saving
to justify another full preparation candidate. The 1M gate remains unchanged.
This assessment authorizes no experiment and changes no production source.

The frozen projection-v2 original-input timeline still attributes 8.868151 ms
of GPU copy time to the original 160 MB four-slot coordinate transport, and
3.057143 ms of host API time to two VMM permission calls. These are different
timeline intervals, not additive independent opportunities. Coordinates remain
the largest transfer. The retained XY representation already uses 80 MB, while
public source transport keeps all four slots and original metadata. The v2
implementation is limited to legacy host preparation; modern SDK preparation
receives device geometry and does not use that host upload path.

The tested routes have concrete limits:

| Route | Measured result | Consequence |
|---|---|---|
| Single physical handle, equal 200 MiB commitment | Complete allocation/map/access/release saving 0.421643 ms | Failed the frozen 0.8 ms prerequisite; no full preparation follow-up |
| Exact metadata recognition and materialization | 1.450575 → 1.068885 ms; 0.381690 ms saved | Full CPU recognition consumed most of the 27,000,024-byte transfer reduction; heterogeneous/late fallbacks cost about 0.978 ms extra |
| Same recognition, SSE2 versus AVX2 | Stream-prefix recognition 1.114500 → 1.085957 ms | Failed the 0.60 ms host prerequisite; immediate-repeat AVX2 also remained 0.893619 ms |
| Cooperative recognition between projection copies | Complete import 10.339575 → 10.096439 ms; 0.243136 ms saved | Failed 0.8 ms; slower than sequential recognition in all five target processes |

The overlap diagnostic now measures the proposed mechanism directly. Recognition
overlap with coordinate DMA/projection rises from 0.067128 to 0.799471 ms, but
gaps in that coordinate sequence rise from 0.198337 to 0.909764 ms. Its sequence
span grows by 0.547682 ms. Pending device work did not establish idle CPU or
an available saving. A single instrumented sample happens to favor cooperative
scheduling; the fixed five-process normal measurements govern the failed gate.

Finite-XY fusion is absent from projection v2, but the existing original-input
profile gives only 0.211744 ms for all `validate_geometry` work and 0.087040 ms
for all `edge_bounds` work. Deleting both entire kernels would be 0.298784 ms;
the removable portion is smaller because required structural checks and edge
outputs remain. The separate bounds pass is 0.143072 ms. These measurements do
not support closing the worst 0.658598 ms missing margin across the four required
1M states, and a prior standalone fusion saving cannot be added unchanged.
Required numerical and structural validation cannot be omitted to meet a gate.

Host coordinate packing has already tested the apparent larger byte reduction.
The original five-million-vertex array spans 160,000,000 bytes. Both older pack
variants produced and transferred exactly 80,000,000 XY bytes, reducing total
preparation H2D from 196,000,024 to 116,000,024 bytes while retaining dimensions
and other metadata. The same fixture's measured costs were:

| Original packing experiment | Warm CPU packing ms | Host allocation/free ms | Complete warm preparation ms |
|---|---:|---:|---:|
| Original four-slot control | 0 | 0 / 0 | 15.983962 |
| Rebuilt explicit-view control | 0 | 0 / 0 | 16.088018 |
| Full pageable XY buffer | 19.000449 | 0.005240 / 1.141746 | 30.401625 |
| Two 4 MiB pinned XY buffers | 7.881231 | 1.322053 / 0.465605 | 16.012475 |

The pageable variant owned 80,003,072 host bytes and the pinned variant owned
8,388,608 bytes. The pageable coordinate enqueue cost was 4.088319 ms; the
bounded pinned pipeline overlapped copies but still did not improve the complete
call. Its CPU loop already uses disjoint `restrict` pointers and 16-byte memcpy
loads/stores per vertex. This is not a proof that it uses an optimal SIMD
implementation, but there is no new disassembly or performance measurement
showing a material defect. A proposed wider-vector coordinate pack would repeat
the same 160 MB source-span/80 MB output transport mechanism. The metadata AVX2
result is a different algorithm and cannot prove coordinate packing throughput.
No packing/SIMD rerun is justified by the current evidence.

Likewise, strided-copy hardware, multiple packing threads, reusable pinned
storage or a new allocator policy would be new unmeasured mechanisms with their
own ownership and admission costs. None is credited here as a supported win.
The earlier failed pinning, edge-warp, mapping and packing archives remain
intact. There is no recommendation to compose failed isolated savings, change
the accepted inputs, loosen caps, remove validation or alter the preparation
protocol.

Source-linked evidence:

- `build/cugeo-geometry-cuda-device-projection-evidence/attempt-1/report.json`
- `build/cugeo-geometry-cuda-device-projection-evidence/attempt-1/profile-1/analysis.json`
- `build/cugeo-geometry-cuda-preparation-assessment/after-single-handle.json`
- `build/cugeo-geometry-cuda-single-handle-evidence/attempt-1/report.json`
- `build/cugeo-geometry-cuda-metadata-encoding-evidence/attempt-1/report.json`
- `build/cugeo-geometry-cuda-metadata-simd-evidence/attempt-1/report.json`
- `build/cugeo-geometry-cuda-metadata-overlap-evidence/attempt-1/measurements/report.json`
- `build/cugeo-geometry-cuda-metadata-overlap-evidence/attempt-1/profile/overlap.sqlite`
- `build/cugeo-geometry-cuda-preparation-profile/xy-attempt-2/report.json`
- `backends/cuda/benchmarks/preparation-profile/packed_xy_import.hpp`
