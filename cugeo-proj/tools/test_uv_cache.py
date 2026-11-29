#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand: check uv rebuilds a source wheel after Python and Rust edits."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="cugeo-proj-uv-cache-") as temporary:
        base = Path(temporary)
        source = base / "source"

        def ignore(directory: str, names: list[str]) -> set[str]:
            ignored = set(shutil.ignore_patterns(
                "__pycache__", "*.egg-info", ".pytest_cache"
            )(directory, names))
            if Path(directory) == ROOT:
                ignored.update({".venv", "target", "build", "dist"} & set(names))
            return ignored

        shutil.copytree(ROOT, source, ignore=ignore)
        env = os.environ.copy()
        for name in list(env):
            if name.startswith("CUGEO_PROJ_") or name in {"UV_PROJECT", "VIRTUAL_ENV"}:
                env.pop(name)
        env.update(UV_CACHE_DIR=str(base / "cache"), CARGO_TARGET_DIR=str(base / "cargo"))

        def sync(name: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["uv", "sync", "--no-editable"], cwd=source,
                env=env | {"UV_PROJECT_ENVIRONMENT": str(base / name)},
                text=True, capture_output=True,
            )

        def require_success(result: subprocess.CompletedProcess[str]) -> None:
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)

        require_success(sync("host"))
        package = source / "cugeo/proj/__init__.py"
        with package.open("a") as stream:
            stream.write("\ncache_invalidation_probe = 914739\n")
        require_success(sync("python-edit"))
        subprocess.run(
            [str(base / "python-edit/bin/python"), "-c",
             "import cugeo.proj; assert cugeo.proj.cache_invalidation_probe == 914739"],
            cwd=base, env=env, check=True,
        )
        with (source / "src/lib.rs").open("a") as stream:
            stream.write('\ncompile_error!("cache invalidation probe");\n')
        result = sync("rust-edit")
        if result.returncode == 0:
            raise AssertionError("uv reused a wheel after an invalid Rust source edit")
        if "cache invalidation probe" not in result.stderr:
            raise RuntimeError(result.stdout + result.stderr)
        print("PASS: Python edit installed; invalid Rust edit rejected")


if __name__ == "__main__":
    main()
