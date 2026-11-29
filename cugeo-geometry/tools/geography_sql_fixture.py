#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline CSV/query projections of the sealed, native-authored Point SQL capture."""

import argparse
import csv
import io
import json
from pathlib import Path
import re

import oracle_manifest

DIRECTORY = Path(__file__).resolve().parents[1] / "crates/execution/tests/fixtures/geography-point"
ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("tests/fixtures/geography-point/inputs.json", "tests/fixtures/geography-point/base.jsonl")


def rendered(directory: Path = DIRECTORY) -> dict[str, bytes]:
    capture = (directory / "capture.sql").read_text()
    output = {}
    inserts = re.findall(r"INSERT INTO (authored_\w+) VALUES\n(.*?);", capture, re.S)
    if len(inserts) != 2:
        raise ValueError("expected the two captured input tables")
    for name, body in inserts:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        columns = ["id", "k", "payload", "location"]
        if name == "authored_left":
            columns.append("use_spheroid")
        writer.writerow(columns)
        rows = list(csv.reader([line.strip().removesuffix(",")[1:-1]
                                for line in body.splitlines()], quotechar="'", skipinitialspace=True))
        if not rows or any(len(row) != len(columns) for row in rows):
            raise ValueError(f"{name}: malformed captured input")
        writer.writerows([["" if value == "NULL" else value for value in row] for row in rows])
        output[f"{name}.csv"] = stream.getvalue().encode()
    queries = re.findall(r"WITH actual AS \(\n(.*?)\n\)\nSELECT jsonb_build_object\('case','([^']+)'", capture, re.S)
    expected = [json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()]
    if not queries or {name for _, name in queries} != {row["case"] for row in expected}:
        raise ValueError("capture queries and stored answers disagree")
    for sql, name in queries:
        output[f"{name}.sql"] = (sql.strip() + "\n").encode()
    frozen = ROOT / "tests/fixtures/geography-point"
    oracle_manifest.check(frozen, json.loads((frozen / "manifest.json").read_bytes()))
    source = json.loads((frozen / "inputs.json").read_bytes())
    answers = {row["id"]: row for row in
               (json.loads(line) for line in (frozen / "base.jsonl").read_text().splitlines())}
    streams = [io.StringIO(newline=""), io.StringIO(newline="")]
    writers = [csv.writer(stream, lineterminator="\n") for stream in streams]
    writers[0].writerow(["id", "name", "location"])
    writers[1].writerow(["id", "location"])
    distances = []
    for prefix, pairs in [("", source["pairs"]), ("sweep/", source["distance_sweep"])]:
        for pair in pairs:
            for order, left, right in [("lr", pair["left"], pair["right"]),
                                        ("rl", pair["right"], pair["left"])]:
                name = f"{prefix}{pair['id']}/{order}"
                row = {"id": len(distances), "name": name}
                for mode in ["sphere", "spheroid"]:
                    answer = answers[f"{name}/{mode}/distance"]
                    if answer["sqlstate"] != "00000":
                        raise ValueError(f"{name}: expected a successful frozen distance")
                    row[f"{mode}_meters"] = answer["row"]["distance_m"]
                writers[0].writerow([row["id"], name, left])
                writers[1].writerow([row["id"], right])
                distances.append(row)
    output.update({f"distance_{side}.csv": stream.getvalue().encode()
                   for side, stream in zip(["left", "right"], streams)})
    output["distances.json"] = (json.dumps(distances, indent=1) + "\n").encode()
    return output


def check(directory: Path = DIRECTORY) -> None:
    oracle_manifest.check(directory, json.loads((directory / "manifest.json").read_bytes()),
                          rendered=rendered(directory), inputs=INPUTS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["render", "check"])
    args = parser.parse_args()
    if args.command == "render":
        for name, data in rendered().items():
            (DIRECTORY / name).write_bytes(data)
    else:
        check()
        print("PASS sealed Point SQL inputs, queries and full rows")


if __name__ == "__main__":
    main()
