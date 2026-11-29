# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write transient Arrow/Parquet inputs for the Sort-input arithmetic model."""
import hashlib
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
for name, divisors in [("bad", [0.0, 2.0, 1.0]), ("good", [1.0, 2.0, None])]:
    table = pa.table({
        "i8": pa.array([1, 1, 2], type=pa.int64()),
        "f8": pa.array([1.0, 1.0, 3.0], type=pa.float64()),
        "g8": pa.array(divisors, type=pa.float64()),
        "name": ["b", "a", "c"],
        "label": ["b", "a", "c"],
        "payload": pa.array([b"x", None, b"x"], type=pa.binary()),
    })
    path = root / f"{name}.parquet"
    pq.write_table(table, path, row_group_size=3)
    print(f"input {name}: rows={len(table)} schema={table.schema} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}", file=sys.stderr)
