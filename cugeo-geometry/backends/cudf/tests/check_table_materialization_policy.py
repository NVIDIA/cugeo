#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source audit for explicit stream/resource native materialization."""

from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
files = [
    root / "src/native_table_state.cpp",
    root / "src/table_materialization_ops.cpp",
    root / "src/table_validity.cu",
]
text = "\n".join(path.read_text(encoding="utf-8") for path in files)

for forbidden in (
    "get_current_device_resource",
    "set_current_device_resource",
    "copy_bitmask",
    "cudf::null_count",
):
    if forbidden in text:
        raise SystemExit(f"forbidden materialization API: {forbidden}")

state = files[0].read_text(encoding="utf-8")
ops = files[1].read_text(encoding="utf-8")
for required in ("context.input_resource()", "cuda::stream_ref", "preflight.row_count"):
    if required not in state:
        raise SystemExit(f"missing explicit materialization evidence: {required}")
for required in ("stream, resource", "stream.get()"):
    if required not in ops:
        raise SystemExit(f"missing explicit allocation/stream evidence: {required}")

projection = (root / "src/native_result_state.cpp").read_text(encoding="utf-8")
compact_projection = re.sub(r"\s+", " ", projection)
if "rmm::device_buffer{}" in projection:
    raise SystemExit("default device_buffer consults the process-wide current resource")
if "rmm::device_buffer{0, execution_stream, result_resource}" not in compact_projection:
    raise SystemExit("missing result resource invariant")
