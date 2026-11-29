<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Signed grouped-count bound

The C++ provider computes an independent signed count bound from the complete
selected point and region row extents, after operand-oriented slice and expected
geometry/key version validation. The division check
`points == 0 || regions <= INT64_MAX / points` never forms an overflowing product.
This private field does not change the public C ABI or a provider-vtable layout.

Every modern grouped execution starts with zeroed counters. Traversal visits an
original point/region occurrence at most once, including repeated geometry/key
values, all point tiles, resumed ring walks and node traversal. Pruning can only
remove visits. Thus each group receives at most the complete domain's pair count;
when that count fits signed Int64, a hardware atomic increment cannot wrap.
Unknown or larger bounds use the existing checked CAS increment, which detects
capacity failure before changing a counter beyond Int64. Cancellation does not
publish a partial grouped result, and a new execution starts fresh counters.

The uint64 candidate/match telemetry bound is separate. A domain may fit uint64
but exceed signed Int64, and then count updates still use checked CAS. The private
`cugeo_geometry_cuda_rt_*` grouped computation uses the same signed proof with its complete original
point and retained logical region row counts, before the first tile. Its
`count_add` fallback does not advance matched-pair telemetry after a failed
checked increment. This is separate from the optional proximity index strategy.

`tests/fragments/metrics.cu` checks independent signed and unsigned product
boundaries. `tests/preparation/count_contracts.cu` compiles the private query
source and checks counters seeded near `INT64_MAX`, capacity errors without
matched-telemetry increments, and bounded/checked equivalence across partial-warp
tiles and repeated continuation. These synthetic arithmetic cases are separate
from pinned PostGIS semantic observations. The SDK grouped-fragment tests cover
duplicate and NULL group keys, signed-limit key assembly and nonzero left slices.
