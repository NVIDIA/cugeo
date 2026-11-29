#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure cugeo-geometry-cudf against changed copies of the build's Phase-0 manifest.

Native configure resolves ID patches through patches/patch-ids.json and named
Velox patches through the selected authority and prepared identity. This reruns the
build's own configure (the cache values --cache holds) three times: with an
unchanged copy of the manifest, which must configure, and with copies whose
last applied patch has an ID the patch set does not list or a digest no patch
file has, which configure must refuse for that cause. Exits 0 when all three
behave so, 1 otherwise or when applied_patches has an unknown profile, and 77 after
printing SKIP when applied_patches is an empty array (a prebuilt-package
candidate).

    check_applied_patches_configure.py --cache <build>/CMakeCache.txt
        --source <backends/cudf> --work-dir <dir> --cmake <cmake>
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_prebuilt_provenance_configure import cache_values, replay_arguments, replay_environment  # noqa: E402

SKIP = 77
REFUSED = "candidate patch verification failed"


def unknown_id(record: dict) -> str:
    if "name" in record:
        record["name"] = "absent-from-the-authority.patch"
        return "Phase-0 applied patches Velox provenance differs"
    record["id"] = "absent_from_the_patch_set"
    return "does not hold: absent_from_the_patch_set; rebuild the dependency closure"


def other_digest(record: dict) -> str:
    record["sha256"] = "0" * 64
    if "name" in record:
        return "Phase-0 applied patches Velox provenance differs"
    return f"patch {record['id']} digest {'0' * 64} differs from"


CASES = (("unchanged", None), ("unknown ID", unknown_id), ("digest mismatch", other_digest))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--cmake", required=True)
    arguments = parser.parse_args()
    cache = cache_values(arguments.cache)
    manifest = json.loads(
        Path(cache["CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST"]).read_text(encoding="utf-8"))
    applied = manifest["sources_and_patches"]["applied_patches"]
    named = isinstance(applied, dict) and applied.get("kind") == "velox-cudf"
    if named:
        applied = applied.get("patches")
    if not isinstance(applied, list) or (named and not applied):
        print("applied_patches has an unknown profile", file=sys.stderr)
        return 1
    if not applied:
        print("SKIP the Phase-0 candidate records no applied patches")
        return SKIP
    work = arguments.work_dir.resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    replay = replay_arguments(cache)
    environment = replay_environment(cache)
    failures = []
    for index, (name, change) in enumerate(CASES):
        case = work / f"case-{index}"
        case.mkdir()
        changed = copy.deepcopy(manifest)
        records = changed["sources_and_patches"]["applied_patches"]
        expected = change((records["patches"] if named else records)[-1]) if change else None
        case_manifest = case / "phase0-candidate-manifest.json"
        case_manifest.write_text(json.dumps(changed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        command = [arguments.cmake, "-S", str(arguments.source.resolve()), "-B", str(case / "build"),
                   "-G", cache["CMAKE_GENERATOR"], *replay, "-DCUGEO_GEOMETRY_CUDF_BUILD_TESTS=OFF",
                   f"-DCUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST={case_manifest}"]
        result = subprocess.run(command, capture_output=True, text=True, env=environment)
        output = " ".join((result.stdout + result.stderr).split())
        if expected is None:
            if result.returncode != 0 or "applied patch" not in output:
                failures.append(f"[{name}] configure failed:\n{result.stdout}{result.stderr}")
                continue
        elif result.returncode == 0:
            failures.append(f"[{name}] configure accepted the changed manifest")
            continue
        elif REFUSED not in output or expected not in output:
            failures.append(f"[{name}] refused for another reason:\n{result.stdout}{result.stderr}")
            continue
        print(f"[{name}] ok")
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
