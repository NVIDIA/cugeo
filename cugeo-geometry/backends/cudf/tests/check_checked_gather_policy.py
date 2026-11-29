#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source checks for the private checked-gather primitive, and its cuDF gather seam.

    check_checked_gather_policy.py <cugeo-geometry-cudf-root> <cudf-checkout> <commit>

The seam is read from cpp/include/cudf/copying.hpp at <commit> through tools/pinned_cudf.py,
never from the checkout's HEAD or work tree. Exit 77 when <cudf-checkout> is absent, after
every source check has passed; nonzero with a reason when the commit is not in it.
"""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pinned_cudf import PinnedSourceError, read_text, require_commit  # noqa: E402

root = Path(sys.argv[1]).resolve()
checkout, commit = Path(sys.argv[2]).resolve(), sys.argv[3]

state = (root / "src/checked_gather.cpp").read_text(encoding="utf-8")
native = (root / "src/checked_gather_native.cpp").read_text(encoding="utf-8")
kernel = (root / "src/checked_gather.cu").read_text(encoding="utf-8")

for forbidden in (
    "get_current_device_resource",
    "set_current_device_resource",
    "out_of_bounds_policy::NULLIFY",
    "negative_index_policy::ALLOWED",
):
    if forbidden in state + native + kernel:
        raise SystemExit(f"forbidden checked-gather API or policy: {forbidden}")

for required in (
    "cudf::out_of_bounds_policy::DONT_CHECK",
    "cudf::negative_index_policy::NOT_ALLOWED",
    "execution_stream",
    "query_resource",
    "std::unique_ptr<std::uint32_t> host_status",
    "retain_context",
    "release_context",
    "retain_resource",
    "release_resource",
    "enter_primary",
    "leave_primary",
    "quarantine(closure)",
    "cleanup_physical_once",
):
    if required not in state + native:
        raise SystemExit(f"missing checked-gather evidence: {required}")

sync_at = state.find("ops.synchronize_status")
gather_at = state.find("ops.gather")
if sync_at < 0 or gather_at < 0 or sync_at >= gather_at:
    raise SystemExit("checked gather is not ordered after status synchronization")
destroy_at = state.find("cleanup_physical_once(closure)")
post_destroy_sync_at = state.find("closure.ops.synchronize_status", destroy_at)
release_at = state.find("closure.lifetime.release_resource", destroy_at)
if min(destroy_at, post_destroy_sync_at, release_at) < 0 or not (
    destroy_at < post_destroy_sync_at < release_at
):
    raise SystemExit("checked gather may release its resource before async destruction retires")
if "value >= request.source_rows" not in kernel or "static_cast<std::int32_t>(value)" not in kernel:
    raise SystemExit("checked-gather kernel lost bounds validation or explicit narrowing")

# native_runtime never calls the private checked gather; Q12's KNN_JOIN
# group bound calls the point-region KNN stage, which gathers
# through its reviewed private wrapper.
runtime = (root / "src/native_runtime.cpp").read_text(encoding="utf-8")
for forbidden in ('#include "checked_gather.hpp"', "execute_checked_gather("):
    if forbidden in runtime:
        raise SystemExit(f"private checked gather bypasses its stage wrapper: {forbidden}")
knn_stage = (root / "src/stage_plan/stage_knn_group_bound_fast.cpp").read_text(encoding="utf-8")
if "execute_point_region_knn_average_top_k(" not in knn_stage:
    raise SystemExit("production point-region KNN stage composition is missing")
# The runtime may name only the checked-gather profile counters.
for name in set(re.findall(r"\w*checked_gather\w*", runtime)) - {
    "checked_gather_calls",
    "checked_gather_rows",
}:
    raise SystemExit(f"unexpected checked-gather runtime reference: {name}")

compat = (root / "src/cudf_compat.hpp").read_text(encoding="utf-8")
gather_calls = [
    [argument.strip() for argument in call.split(",")]
    for call in re.findall(r"cudf_compat::gather\s*\(([^;]*)\)\s*;", native)
]
if not gather_calls or any(arguments[-3:] != ["stream", "resource", "resource"]
                           for arguments in gather_calls):
    raise SystemExit("checked gather does not pass the query resource as output and temporary")
if "cudf::memory_resources{output, temporary}" not in compat:
    raise SystemExit("memory_resources gather path does not route both output and temporary allocations")

# Exit 77 is the ctest SKIP_RETURN_CODE: only the seam check below needs the
# adjacent checkout.
if not checkout.exists():
    print(f"SKIP adjacent cuDF checkout is absent: {checkout}")
    raise SystemExit(77)
try:
    require_commit(checkout, commit)
    header = read_text(checkout, commit, "cpp/include/cudf/copying.hpp")
except PinnedSourceError as error:
    raise SystemExit(str(error))
if not re.search(
    r"gather\s*\(\s*table_view const&[^;]{0,1000}?"
    r"negative_index_policy\s+\w+[^;]{0,500}?"
    r"(?:cuda::stream_ref|rmm::cuda_stream_view)\s+\w+[^;]{0,500}?"
    r"(?:rmm::device_async_resource_ref|cudf::memory_resources)\s+\w+",
    header,
    re.DOTALL,
):
    raise SystemExit(f"cuDF {commit} lost gather negative-policy/stream/resource seam")

print(f"checked-gather policy and cuDF {commit} gather seam verified")
