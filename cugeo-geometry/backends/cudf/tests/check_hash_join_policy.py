#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source audit: libcudf hash-join sizes and retrievals go through cudf_compat.

cudf_compat raises every allocation failure of a hash-join size or retrieval
as rmm::out_of_memory (src/cudf_compat.hpp, inner_join_count). Outside
src/cudf_compat.*, no source under src/ calls a hash_join size or retrieval
member, or a free cudf hash join that sizes its output that way.

Usage: check_hash_join_policy.py <cugeo-geometry-cudf source root>
Exit status 0 when every source passes; otherwise each offending line is
printed and the status is 1.
"""

from pathlib import Path
import re
import sys

FORBIDDEN = re.compile(
    r"(?:\.|->)(?:inner|left|full)_join(?:_size)?\s*\("
    r"|\bcudf::(?:inner|left|full)_join\s*\("
)

root = Path(sys.argv[1]).resolve()
offences = []
for path in sorted((root / "src").rglob("*")):
    if path.suffix not in {".cpp", ".cu", ".hpp", ".cuh", ".h"}:
        continue
    if path.stem == "cudf_compat":
        continue
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if FORBIDDEN.search(line):
            offences.append(f"{path.relative_to(root)}:{number}: {line.strip()}")
if offences:
    print("hash-join calls outside src/cudf_compat.*:", *offences, sep="\n")
    sys.exit(1)
