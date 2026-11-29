#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that cuDF 26.12 at the pinned commit retains the private F3 view seam.

    check_cudf_forward_port_contract.py <cudf-checkout> <commit>

Reads the headers at <commit> with tools/pinned_cudf.py, never the checkout's HEAD or
work tree. Exit 77 when <cudf-checkout> is absent; nonzero with a reason when the commit
is not in it or a seam is missing. The operational target remains compiled and linked
solely against the hash-verified stock closure.
"""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pinned_cudf import PinnedSourceError, read_text, require_commit  # noqa: E402

checkout, commit = Path(sys.argv[1]).resolve(), sys.argv[2]
if not checkout.exists():
    print(f"SKIP adjacent cuDF checkout is absent: {checkout}")
    raise SystemExit(77)

try:
    require_commit(checkout, commit)
    version = read_text(checkout, commit, "VERSION").strip()
    if not version.startswith("26.12."):
        raise SystemExit(f"expected cuDF 26.12 at {commit}, found {version!r}")
    column = read_text(checkout, commit, "cpp/include/cudf/column/column_view.hpp")
    table = read_text(checkout, commit, "cpp/include/cudf/table/table_view.hpp")
    stream = read_text(checkout, commit, "cpp/include/cudf/utilities/default_stream.hpp")
except PinnedSourceError as error:
    raise SystemExit(str(error))
if not re.search(
    r"column_view\s*\(\s*data_type\s+type\s*,\s*size_type\s+size\s*,"
    r"[\s\S]{0,500}?bitmask_type\s+const\*\s+null_mask\s*,"
    r"\s*size_type\s+null_count\s*,\s*size_type\s+offset",
    column,
):
    raise SystemExit("26.12 column_view lost explicit null-count/offset seam")
if not re.search(
    r"table_view_base\s*\(\s*std::vector<ColumnView>\s+const&\s+cols\s*,"
    r"\s*size_type\s+num_rows\s*\)",
    table,
):
    raise SystemExit("26.12 table_view lost explicit-row constructor")
if "cuda::stream_ref" not in stream:
    raise SystemExit("26.12 public stream seam is not cuda::stream_ref")

print(f"cuDF forward-port contract: version={version} commit={commit}")
