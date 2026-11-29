#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture and validate fresh-process Buffer profile samples from registered cases."""

import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

from spatialbench_generalization import run
from spatialbench_generalization.profile import read_profile

PARENTS = (
    "nv-fn-buffer-building-parent", "nv-fn-buffer-trip-parent",
    "nv-fn-buffer-building-quad8-parent", "nv-fn-buffer-trip-quad8-parent",
    "nv-fn-buffer-building-quad8-prefix-parent", "nv-fn-buffer-trip-quad8-prefix-parent",
    "nv-fn-buffer-building-quad8-decimal-parent", "nv-fn-buffer-trip-quad8-decimal-parent",
    "nv-fn-buffer-building-mitre-garbage-parent", "nv-fn-buffer-trip-mitre-garbage-parent",
)
PARTITIONS = {"sf1": {"building": 1, "trip": 2},
              "sf10": {"building": 1, "trip": 15},
              "sf100": {"building": 1, "trip": 154}}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(args, case: dict) -> dict:
    root = Path(args.data).resolve()
    files = [Path(args.sx).resolve(), Path(args.native).resolve(), case["dir"] / "query.sql",
             case["dir"] / "case.toml", Path(__file__), Path(run.__file__),
             Path(run.__file__).with_name("profile.py")]
    for table in case["tables"].values():
        parts = sorted((root / args.scale / table).glob("*.parquet"))
        if len(parts) != PARTITIONS[args.scale][table]:
            raise ValueError(f"incomplete Parquet input for {args.scale}/{table}: {len(parts)} parts")
        files.extend(parts)
    native_identity = Path(args.native).resolve().parent / "cugeo-geometry-cudf-build-identity.json"
    if not native_identity.is_file():
        raise ValueError(f"missing native build identity: {native_identity}")
    files.append(native_identity)
    if any(not path.is_file() for path in files):
        raise ValueError("missing binary, native library, case or tool source")
    repo = run.REPO.parent
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=repo):
        raise ValueError("source worktree is not clean")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=repo, text=True).strip()
    return {"case": case["id"], "scale": args.scale, "commit": commit, "tree": tree,
            "files": {str(path): digest(path) for path in files}}


def validate_round(record: dict, expected: dict, repeat: int) -> list[float]:
    if record.get("identity") != expected or record.get("warmup") != 1:
        raise ValueError("sample identity or warmup differs")
    samples = record.get("samples")
    if not isinstance(samples, list) or len(samples) != repeat:
        raise ValueError(f"expected {repeat} samples")
    values = []
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("malformed sample")
        value = sample.get("e2e_ms")
        if (type(sample.get("rc")) is not int or sample["rc"] != 0
                or sample.get("profile_error") is not None or isinstance(value, bool)
                or not isinstance(value, (int, float))):
            raise ValueError("failed or unprofiled query is not a sample")
        if not 0 <= value < float("inf"):
            raise ValueError("invalid sample interval")
        values.append(value)
    return values


def summarize(rounds: list[dict], expected: dict, repeat: int) -> dict:
    if len(rounds) != 2:
        raise ValueError("expected two rounds")
    first, second = (validate_round(r, expected, repeat) for r in rounds)
    seen = set()
    for record in rounds:
        for sample in record["samples"]:
            for name in ("err", "tsv"):
                raw = sample.get(name)
                if not isinstance(raw, str) or not raw:
                    raise ValueError(f"missing sample {name} path")
                path = Path(raw).resolve()
                if not path.is_file():
                    raise ValueError(f"missing sample {name} file: {path}")
                if path in seen:
                    raise ValueError(f"shared sample evidence: {path}")
                seen.add(path)
    values = first + second
    median = statistics.median(values)
    spread = max(values) - min(values)
    drift = abs(statistics.median(first) - statistics.median(second))
    return {"median_ms": median, "samples_ms": values, "spread_ms": spread,
            "round_difference_ms": drift,
            "stable": (spread <= 2 or median > 0 and spread / median <= 0.03)
                      and (drift <= 2 or median > 0 and drift / median <= 0.03)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("identity", "sample", "summarize"))
    parser.add_argument("--case", choices=PARENTS, required=True)
    parser.add_argument("--scale", choices=("sf1", "sf10", "sf100"), required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--sx", required=True)
    parser.add_argument("--native", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--rounds", nargs="*", type=Path)
    parser.add_argument("--repeat", type=int, choices=(5, 20), default=5)
    args = parser.parse_args()
    try:
        [case] = run.load_cases([args.case])
        current = identity(args, case)
        if args.command == "identity":
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x") as target:
                json.dump(current, target, indent=2)
            return
        if args.identity is None or json.loads(args.identity.read_text()) != current:
            raise ValueError("missing or changed input/build identity")
        if args.command == "summarize":
            round_paths = args.rounds or []
            if len(round_paths) != 2 or len({path.resolve() for path in round_paths}) != 2:
                raise ValueError("expected two distinct round files")
            result = summarize([json.loads(path.read_text()) for path in round_paths], current, args.repeat)
            with args.out.open("x") as target:
                json.dump(result, target, indent=2)
            if not result["stable"]:
                raise ValueError("sample spread or round agreement exceeds threshold")
            return
        if args.out.exists():
            raise ValueError("attempt output already exists")
        args.out.mkdir(parents=True)
        run.DATA = Path(args.data).resolve()
        env = dict(run.os.environ, CUGEO_GEOMETRY_CUDF_LIBRARY=str(Path(args.native).resolve()), CUGEO_GEOMETRY_CUDF_QUERY_PROFILE="1")
        samples = []
        for index in range(args.repeat + 1):
            result = run.run_engine(case, args.scale, args.out, 1800, str(Path(args.sx).resolve()),
                                    env, f"-{index}")
            result["other_stages"] = read_profile(Path(result["err"]).read_text(errors="replace")).other_stages
            (args.out / f"sample-{index}.json").write_text(json.dumps(result, indent=2))
            if result["rc"] != 0 or result["profile_error"]:
                raise ValueError(f"query attempt {index} failed; retained at {args.out}")
            if index:
                samples.append(result)
        with (args.out / "round.json").open("x") as target:
            json.dump({"identity": current, "warmup": 1, "samples": samples}, target, indent=2)
    except (OSError, ValueError, json.JSONDecodeError, run.ScopeFailure) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
