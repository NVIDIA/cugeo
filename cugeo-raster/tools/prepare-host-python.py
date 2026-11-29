# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a private host-test venv from locked runtime dependencies and the selected GDAL/NumPy pair.

Run with the selected base interpreter: prepare-host-python.py ENV EVIDENCE [--cuda-major 12|13].
Base prerequisites, dependency export/install and private-environment validation fail closed.
The environment is rebuilt each time; the base interpreter's packages are never installed into.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

RASTER = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(RASTER))


def probe() -> dict:
    import jsonschema
    import numpy
    from packaging.requirements import Requirement
    from osgeo import gdal, gdal_array
    from scripts.generate_jpeg2000_qualification import GDAL_VERSION

    dependencies = tomllib.loads((RASTER / "pyproject.toml").read_text())["project"]["dependencies"]
    numpy_requirement = next(Requirement(value) for value in dependencies if Requirement(value).name == "numpy")
    if numpy.__version__ not in numpy_requirement.specifier:
        raise SystemExit(f"raster host requires {numpy_requirement}, found NumPy {numpy.__version__}")
    observed = gdal.VersionInfo("RELEASE_NAME")
    if not isinstance(GDAL_VERSION, str) or not GDAL_VERSION or observed != GDAL_VERSION:
        raise SystemExit(f"raster host requires GDAL {GDAL_VERSION!r}, found {observed!r}")
    gdal.UseExceptions()
    expected = numpy.array([[3, 7], [11, 19]], dtype=numpy.uint16)
    dataset = gdal.GetDriverByName("MEM").Create("", 2, 2, 1, gdal.GDT_UInt16)
    band = dataset.GetRasterBand(1)
    band.WriteArray(expected)
    if not numpy.array_equal(band.ReadAsArray(), expected):
        raise SystemExit("raster host GDAL/NumPy array round trip failed")
    return {
        "python": sys.executable,
        "prefix": sys.prefix,
        "path": [str(Path(value).resolve()) for value in sys.path if value and Path(value).resolve() != RASTER],
        "numpy": [numpy.__version__, str(Path(numpy.__file__).resolve())],
        "gdal": [observed, str(Path(gdal.__file__).resolve())],
        "gdal_array": str(Path(gdal_array.__file__).resolve()),
    }


def check(record: Path, environment: Path) -> None:
    import affine
    from packaging.version import Version

    base = json.loads(record.read_text())
    current = probe()
    if any(current[key] != base[key] for key in ("numpy", "gdal", "gdal_array")):
        raise SystemExit("raster host private environment changed the base GDAL/NumPy pair")
    if Version(affine.__version__) != Version("3.0.1"):
        raise SystemExit(f"raster host qualification requires affine 3.0.1, found {affine.__version__!r}")
    if not Path(affine.__file__).resolve().is_relative_to(environment):
        raise SystemExit("raster host affine must be installed in the private environment")
    import cugeo.proj
    current["cugeo_proj"] = str(Path(cugeo.proj.__file__).resolve())
    if not Path(cugeo.proj.__file__).resolve().is_relative_to(environment):
        raise SystemExit("raster host cugeo-proj must be installed in the private environment")
    current["affine"] = [affine.__version__, str(Path(affine.__file__).resolve())]
    (record.parent / "python-private.json").write_text(json.dumps(current, indent=2) + "\n")
    print(json.dumps(current, indent=2))


def prepare(environment: Path, evidence: Path, *, cuda_major: int | None = None) -> None:
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "python-private.json").unlink(missing_ok=True)
    base = probe()
    record = evidence / "python-base.json"
    record.write_text(json.dumps(base, indent=2) + "\n")
    if environment.exists():
        shutil.rmtree(environment)
    requirements = evidence / "python-runtime.txt"
    subprocess.run([
        "uv", "export", "--project", str(RASTER), "--locked", "--no-default-groups", "--no-dev",
        "--no-emit-project", "--prune", "numpy", "--prune", "cugeo-proj", "--output-file", str(requirements),
    ], check=True)
    subprocess.run(["uv", "venv", "--python", sys.executable, str(environment)], check=True)
    python = environment / "bin/python"
    subprocess.run([
        "uv", "pip", "install", "--python", str(python), "--no-deps", "--require-hashes",
        "--requirement", str(requirements),
    ], check=True)
    site_packages = Path(subprocess.check_output([
        str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))",
    ], text=True).strip())
    if not site_packages.is_relative_to(environment):
        raise SystemExit("raster host venv site-packages escaped its private environment")
    (site_packages / "cugeo_raster_host_base.pth").write_text("\n".join(base["path"]) + "\n")
    private_env = os.environ.copy()
    private_env.pop("PYTHONPATH", None)
    library = Path(os.environ["CUGEO_PROJ_LIBRARY"]).resolve(strict=True)
    for name in list(private_env):
        if name.startswith("CUGEO_PROJ_PREBUILT_") or name in (
            "CUGEO_PROJ_BUILD_CUDA", "CUGEO_PROJ_CUDA_MAJOR",
        ):
            private_env.pop(name)
    if cuda_major is None:
        private_env["CUGEO_PROJ_PREBUILT_LIBRARY"] = str(library)
    else:
        private_env.update(CUGEO_PROJ_BUILD_CUDA="1", CUGEO_PROJ_CUDA_MAJOR=str(cuda_major))
        private_env[f"CUGEO_PROJ_PREBUILT_CUDA{cuda_major}_LIBRARY"] = str(library)
    subprocess.run([
        "uv", "pip", "install", "--python", str(python), "--no-deps", "--no-build-isolation",
        str(RASTER.parent / "cugeo-proj"),
    ], env=private_env, check=True)
    subprocess.run([str(python), str(Path(__file__).resolve()), "--check", str(record), str(environment)],
                   env=private_env, check=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--check":
        check(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("environment", type=Path)
        parser.add_argument("evidence", type=Path)
        parser.add_argument("--cuda-major", type=int, choices=(12, 13))
        args = parser.parse_args()
        prepare(args.environment.resolve(), args.evidence.resolve(), cuda_major=args.cuda_major)
