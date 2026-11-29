# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rewrite the checked-in Q10 local-file fixture with Arrow large types.

Run from the project root with `uv run python <this file>`. The WKB
columns become large_binary and the zone name becomes large_string; values,
nullability and every other column are unchanged. libcudf decides between
Int32 and Int64 offsets from payload size (LIBCUDF_LARGE_STRINGS_THRESHOLD),
not from the Arrow large type, so the live test also sets that threshold to
force Int64 offsets through the scan, WKB decode and streamed chunks.
"""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "spatialbench-q10-local-files"
LARGE = {
    "t_pickuploc": pa.large_binary(),
    "z_boundary": pa.large_binary(),
    "z_name": pa.large_string(),
}


def widen(table: pa.Table) -> pa.Table:
    fields = [
        field.with_type(LARGE[field.name]) if field.name in LARGE else field
        for field in table.schema
    ]
    return table.cast(pa.schema(fields, metadata=table.schema.metadata))


for name in ("trip", "zone"):
    table = widen(pq.read_table(SOURCE / f"{name}.parquet"))
    pq.write_table(table, HERE / f"{name}.parquet")
