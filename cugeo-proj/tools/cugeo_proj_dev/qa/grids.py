# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch or verify the pinned published vertical grids; fail on any missing or changed byte.

Run as a script: grids.py {fetch|check} DIRECTORY [MANIFEST]. The default
manifest is config/nightly-grids.json. Fetch uses only the manifest's official
PROJ-data URLs and verifies size and SHA256 before publishing each file.
`pin INVENTORY` regenerates the manifest from official files.geojson and the
published-grid test's declared Case inputs; it downloads nothing.
"""

import hashlib
import ast
import json
import re
from pathlib import Path
import subprocess
import sys
import tempfile

MANIFEST = Path(__file__).resolve().parents[3] / "config/nightly-grids.json"


def verify(path, row):
    if path.stat().st_size != row["size"] or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"grid identity differs: {path.name}")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "pin":
        inventory = Path(sys.argv[2])
        tree = ast.parse((MANIFEST.parents[1] / "python_tests/test_real_vertical_grids.py").read_text())
        declared = next(node.value for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "CASES" for target in node.targets))
        if not isinstance(declared, ast.Dict) or not declared.values:
            raise ValueError("missing published-grid cases")
        names = set()
        for case in declared.values:
            if not isinstance(case, ast.Call) or not isinstance(case.func, ast.Name) or case.func.id != "Case":
                raise ValueError("unrecognized published-grid case")
            names.add(ast.literal_eval(case.args[0]))
        features = {row["properties"]["name"]: row["properties"] for row in json.loads(inventory.read_text())["features"]}
        grids = []
        for name in sorted(names):
            row = features[name]
            grids.append({"name": name,
                "url": f"https://raw.githubusercontent.com/OSGeo/PROJ-data/master/{row['source_id']}/{name}",
                "size": row["file_size"], "sha256": row["sha256sum"], "source": row["source"],
                "source_url": row["source_url"], "published_url": row["url"]})
        record = {"inventory_url": "https://raw.githubusercontent.com/OSGeo/PROJ-data/master/files.geojson",
            "inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(), "grids": grids}
        MANIFEST.write_text(json.dumps(record, indent=2) + "\n")
        return
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ("fetch", "check"):
        raise ValueError("usage: grids.py {fetch|check} DIRECTORY [MANIFEST]")
    manifest = Path(sys.argv[3]) if len(sys.argv) == 4 else MANIFEST
    record = json.loads(manifest.read_text())
    rows = record["grids"]
    if (not rows or len({row["name"] for row in rows}) != len(rows)
            or any(Path(row["name"]).name != row["name"] or not row["name"].endswith(".tif")
                or not row["url"].startswith("https://raw.githubusercontent.com/OSGeo/PROJ-data/")
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or type(row["size"]) is not int or row["size"] <= 0 for row in rows)):
        raise ValueError("empty or invalid published-grid manifest")
    directory = Path(sys.argv[2])
    if sys.argv[1] == "fetch":
        directory.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = directory / row["name"]
        if not path.exists() and sys.argv[1] == "fetch":
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                temporary = Path(scratch) / row["name"]
                subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--max-time", "600",
                    "--output", str(temporary), row["url"]], check=True)
                verify(temporary, row)
                temporary.replace(path)
        verify(path, row)
    print(json.dumps(record | {"directory": str(directory.resolve()), "manifest_sha256":
        hashlib.sha256(manifest.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL published grids: {error}")
