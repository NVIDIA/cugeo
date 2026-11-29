# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One real public grid request in a process with the native boundary fixture."""

import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from cugeo.raster import Affine
from cugeo.raster._ffi.errors import error_record
from cugeo.raster._ffi.facade import library
from cugeo.raster._ffi.structures import _Grid, _GridOverride


ROOT = Path(__file__).resolve().parents[1]
reference = importlib.util.spec_from_file_location(
    "grid_reference_checks",ROOT/"python_tests/test_suggested_output.py")
reference_checks = importlib.util.module_from_spec(reference)
reference.loader.exec_module(reference_checks)


def run():
    if os.environ.get("CUGEO_GRID_HELPER") == "idle":
        subprocess.run(["/bin/true"], check=True)
    elif os.environ.get("CUGEO_GRID_HELPER") == "participant":
        env = dict(os.environ)
        del env["CUGEO_GRID_HELPER"]
        subprocess.run([sys.executable, __file__], env=env, stdout=subprocess.DEVNULL, check=True)
    expected_code = int(os.environ["CUGEO_GRID_EXPECTED_CODE"])
    if os.environ.get("CUGEO_GRID_BOUNDS"):
        fixture = json.loads((ROOT/"tests/data/grid_utilities.json").read_text())
        case = next(c for c in fixture["envelopes"] if c["name"] == "nonlinear" and c["densify_pts"] == 21)
        output = (ct.c_double*4)(7,7,7,7)
        error = error_record()
        code = library().cugeo_raster_transform_bounds(
            fixture["crs"][str(case["source"])].encode(),
            fixture["crs"][str(case["target"])].encode(),
            (ct.c_double*4)(*case["bounds"]),case["densify_pts"],output,ct.byref(error))
        assert (code,error.code) == (expected_code,expected_code), (code,error.code)
        if code:
            assert tuple(output) == (0,)*4, tuple(output)
        else:
            assert all(abs(a-b) <= case["atol"]+1e-12*abs(b)
                       for a,b in zip(output,case["expected"]))
        required = case["bounds"]
    else:
        fixture = json.loads((ROOT/"tests/data/suggested_output.json").read_text())
        if os.environ.get("CUGEO_GRID_PAIR"):
            source,target = (v.encode() for v in json.loads(os.environ["CUGEO_GRID_PAIR"]))
            case = dict(width=7,height=9,bounds=[0,0,1,1])
            index = None
        else:
            index,case = next((i,c) for i,c in enumerate(fixture["cases"])
                              if c["name"] == os.environ["CUGEO_GRID_CASE"])
            source = fixture["crs"][case["source"]].encode()
            target = fixture["crs"][case["target"]].encode()
        request = _GridOverride();request.abi_size = ct.sizeof(request)
        output = _Grid(ct.sizeof(_Grid),23,17,19,(ct.c_double*6)(*([7]*6)))
        error = error_record()
        if os.environ.get("CUGEO_GRID_ORDINARY"):
            import numpy as np
            from cugeo.raster import CugeoRasterError
            from cugeo.raster.warp import reproject

            transform = case.get("original_transform", case.get("planning_transform"))
            if transform is None:
                left, bottom, right, top = case["bounds"]
                transform = (left, (right-left)/case["width"], 0,
                    top, 0, (bottom-top)/case["height"])
            values = np.arange(case["height"] * case["width"], dtype=np.uint16).reshape(case["height"], case["width"])
            try:
                reproject(values, src_transform=Affine.from_gdal(*transform),
                    src_crs=source.decode(), dst_crs=target.decode())
                code = 0
            except CugeoRasterError as caught:
                code = caught.code
            assert code == expected_code, (code, expected_code)
            print(json.dumps({"required_source_domain": [], "code": code}))
            return
        elif "planning_transform" in case:
            grid = _Grid(ct.sizeof(_Grid),0,case["width"],case["height"],
                         (ct.c_double*6)(*case["planning_transform"]))
            code = library().cugeo_raster_suggested_output(
                ct.byref(grid),0,source,target,ct.byref(request),ct.byref(output),ct.byref(error))
        else:
            code = library().cugeo_raster_calculate_default_transform(
                case["width"],case["height"],(ct.c_double*4)(*case["bounds"]),
                source,target,ct.byref(request),ct.byref(output),ct.byref(error))
        assert (code,error.code) == (expected_code,expected_code), (code,error.code)
        if code:
            cleared = _Grid(ct.sizeof(_Grid),0,0,0,(ct.c_double*6)())
            assert bytes(output) == bytes(cleared), bytes(output).hex()
        else:
            reference_checks.SuggestedOutput().compare_grid(
                (Affine.from_gdal(*output.transform),output.width,output.height),case)
        required = [struct.unpack("=d",struct.pack("=Q",v))[0]
                    for v in fixture["source_domains"][index]["exact_enclosure_bits"]] if index is not None else []
    print(json.dumps({"required_source_domain":required,"code":code}))


if __name__ == "__main__":
    run()
