#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""List or explicitly remove one characterization corpus/result/scratch tree."""

from __future__ import annotations

import argparse
import pathlib
import shutil




def tree_bytes(path: pathlib.Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=pathlib.Path)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument(
        "--confirm",
        help="exact absolute target path; omission performs a read-only listing",
    )
    arguments = parser.parse_args()
    target = arguments.path.resolve()
    root = arguments.data_root.resolve()
    allowed_roots = [root / name for name in ("corpus", "results", "scratch")]
    if target == root or not any(target.is_relative_to(value) for value in allowed_roots):
        parser.error("target must be below DATA_ROOT/corpus, DATA_ROOT/results, or DATA_ROOT/scratch")
    if not target.exists():
        parser.error(f"target does not exist: {target}")
    size = tree_bytes(target) if target.is_dir() else target.stat().st_size
    print(f"target: {target}")
    print(f"bytes: {size}")
    if arguments.confirm is None:
        print(f"not removed; rerun with --confirm '{target}'")
        return
    if pathlib.Path(arguments.confirm).resolve() != target or arguments.confirm != str(target):
        parser.error("--confirm must exactly equal the printed absolute target path")
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    print(f"removed: {target}")
    print("recovery: unavailable (filesystem deletion)")


if __name__ == "__main__":
    main()
