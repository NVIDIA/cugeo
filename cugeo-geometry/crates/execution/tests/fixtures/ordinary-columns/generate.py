# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate two small tables covering every ordinary (non-geometry) column type.

Run from the project root with `uv run --group benchmark python <this file>`.
`items` has one column per native ordinary type, nullable where a NULL is
meaningful: Int32 keys, Boolean, Int64, Float64, text, binary (including a
NUL byte, a non-UTF-8 byte and an empty value) and millisecond and
microsecond timestamps. `owners` is keyed by an Int32 so an equality join
and a group key both use Int32 columns.

``--ordering-expectations generate|check`` writes or checks only the DISTINCT
ordering answers, modeled from the existing Parquet input without a SQL engine.
"""

from datetime import datetime
import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def ordering_expectations() -> dict[str, str]:
    """Model DISTINCT projections and ordering directly from the Parquet inputs."""
    rows = pq.read_table(
        HERE / "items.parquet", columns=["i_owner", "i_flag", "i_label"]
    ).to_pylist()

    def nulls_first(value):
        return (value is not None, value)

    def nulls_last(value):
        return (value is None, value)

    def tsv(headers, records):
        def cell(value):
            if value is None:
                return r"\N"
            if isinstance(value, bool):
                return str(value).lower()
            return str(value)

        return "\t".join(headers) + "\n" + "".join(
            "\t".join(cell(value) for value in row) + "\n" for row in records
        )

    pairs = sorted(
        {(row["i_owner"], row["i_flag"]) for row in rows},
        key=lambda row: (nulls_first(row[0]), row[1] is None, not row[1]),
    )
    owners = sorted({row["i_owner"] for row in rows}, key=nulls_first)
    labels = sorted(
        {(row["i_label"], row["i_owner"]) for row in rows},
        key=lambda row: (nulls_first(row[0]), nulls_last(row[1])),
    )
    return {
        "owner_flag": tsv(["i_owner", "i_flag"], pairs),
        "shifted_flag": tsv(
            ["shifted", "i_flag"],
            [(None if owner is None else owner + 1, flag) for owner, flag in pairs],
        ),
        "owner": tsv(["i_key"], [(owner,) for owner in owners]),
        "label_owner": tsv(["label", "owner"], labels),
    }


def write_ordering_expectations(*, check: bool = False) -> None:
    path = HERE / "distinct-ordering.json"
    expected = json.dumps(ordering_expectations(), indent=2) + "\n"
    if check:
        if path.read_text() != expected:
            raise SystemExit(f"{path.name} differs from the Parquet input model")
    else:
        path.write_text(expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordering-expectations", choices=("generate", "check"))
    args = parser.parse_args()
    if args.ordering_expectations:
        write_ordering_expectations(check=args.ordering_expectations == "check")
        return
    base = datetime(2024, 1, 2, 3, 4, 5)
    items = pa.table(
        {
            "i_key": pa.array([1, 2, 3, 4, 5, 6], pa.int32()),
            "i_owner": pa.array([10, 20, 10, None, 30, 20], pa.int32()),
            "i_flag": pa.array([True, False, None, True, False, True], pa.bool_()),
            "i_count": pa.array([7, -3, 0, 9_000_000_000, 12, 5], pa.int64()),
            "i_score": pa.array([1.5, None, -2.25, 0.0, 1e10, 3.0], pa.float64()),
            "i_label": pa.array(["alpha", "beta", None, "gamma", "", "delta"], pa.string()),
            "i_blob": pa.array(
                [b"\x01\x02", b"\x00\xff", None, b"", b"abc", b"\x7f"], pa.binary()
            ),
            "i_seen_us": pa.array(
                [base.replace(microsecond=i * 1001) for i in range(5)] + [None],
                pa.timestamp("us"),
            ),
            "i_seen_ms": pa.array(
                [base.replace(second=i) for i in range(6)], pa.timestamp("ms")
            ),
        }
    )
    owners = pa.table(
        {
            "o_id": pa.array([10, 20, 30, 40], pa.int32()),
            "o_name": pa.array(["north", "south", "east", "west"], pa.string()),
        }
    )
    pq.write_table(items, HERE / "items.parquet")
    pq.write_table(owners, HERE / "owners.parquet")
    write_ordering_expectations()


if __name__ == "__main__":
    main()
