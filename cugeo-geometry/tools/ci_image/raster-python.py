#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print external raster requirements or qualify the CI base GDAL/NumPy pair.

The checkout builds cugeo-proj. Raster's generator owns the GDAL version;
its locked runtime owns NumPy. Missing requirements or failed array I/O fail.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def gdal_version(path):
    values = [ast.literal_eval(node.value) for node in ast.parse(path.read_text()).body
              if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == "GDAL_VERSION" for target in node.targets)]
    if len(values) != 1 or not isinstance(values[0], str) or not values[0]:
        raise ValueError("missing raster GDAL version pin")
    return values[0]


def requirements(project, section):
    data = tomllib.loads(project.read_text())
    values = data["build-system"]["requires"] if section == "build" else data["project"]["dependencies"]
    external = [value for value in values if canonicalize_name(Requirement(value).name) != "cugeo-proj"]
    if not external:
        raise ValueError("no external raster requirements")
    return external


def probe(project, pin):
    import numpy
    from osgeo import _gdal_array, gdal

    expected_version = gdal_version(pin)
    observed = gdal.VersionInfo("RELEASE_NAME")
    if observed != expected_version or importlib.metadata.version("GDAL") != expected_version:
        raise ValueError(f"requires GDAL bindings and runtime {expected_version}, found {observed}")
    numpy_requirement = next(Requirement(value) for value in requirements(project, "runtime")
                             if canonicalize_name(Requirement(value).name) == "numpy")
    if numpy.__version__ not in numpy_requirement.specifier:
        raise ValueError(f"requires {numpy_requirement}, found NumPy {numpy.__version__}")
    gdal.UseExceptions()
    expected = numpy.array([[3, 7], [11, 19]], dtype=numpy.uint16)
    dataset = gdal.GetDriverByName("MEM").Create("", 2, 2, 1, gdal.GDT_UInt16)
    band = dataset.GetRasterBand(1)
    if band.WriteArray(expected) != 0:
        raise ValueError("GDAL WriteArray failed")
    actual = band.ReadAsArray()
    if actual.dtype != expected.dtype or not numpy.array_equal(actual, expected):
        raise ValueError("GDAL/NumPy array round trip failed")
    native = Path(_gdal_array.__file__).resolve()
    print(json.dumps({"python": sys.executable, "machine": platform.machine(),
                      "numpy": [numpy.__version__, numpy.__file__],
                      "gdal": [observed, gdal.__file__], "gdal_array": str(native),
                      "gdal_array_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                      "samples": actual.tolist()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    external = commands.add_parser("requirements")
    external.add_argument("project", type=Path)
    external.add_argument("section", choices=("build", "runtime"))
    version = commands.add_parser("gdal-version")
    version.add_argument("pin", type=Path)
    check = commands.add_parser("probe")
    check.add_argument("project", type=Path)
    check.add_argument("pin", type=Path)
    args = parser.parse_args()
    if args.command == "requirements":
        print("\n".join(requirements(args.project, args.section)))
    elif args.command == "gdal-version":
        print(gdal_version(args.pin))
    else:
        probe(args.project, args.pin)
