# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the installed host composition and canonical catalog declarations."""

import ctypes as ct
import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    report, selection, safe, tiff, prefix, order = sys.argv[1:]
    prefix = Path(prefix).resolve()
    assert order in ('core-first', 'example-first')
    if order == 'core-first':
        import cugeo.raster as raster
        raster.diagnostics.capabilities()
    import cugeo_raster_example as example
    assert Path(example.__file__).resolve().is_relative_to(prefix)
    assert Path(os.environ["CUGEO_RASTER_EXAMPLE_LIBRARY"]).resolve().is_relative_to(prefix)
    assert sys.prefix == str(prefix)
    assert "cupy" not in sys.modules
    selected = selection == "standard"
    assert selection in ("standard", "core-only")
    literal = np.array([1,101,2,102,3,103,4,104,5,105,6,106], dtype=np.uint16)
    source = np.full(14, 0xdead, dtype=np.uint16)
    source[1:13] = literal
    saved_source = source.copy()
    scratch = np.full(22, 0xdead, dtype=np.uint16)
    destination = scratch.copy()
    status = np.full(8, 0xa5, dtype=np.uint8)
    src = source[1:13].reshape(2,3,2).transpose(2,0,1)
    tmp = np.ndarray((2,2,3), dtype=np.uint16, buffer=scratch, offset=2, strides=(20,8,2))
    dst = np.ndarray((2,2,3), dtype=np.uint16, buffer=destination, offset=2, strides=(20,8,2))
    assert example.copy_shift_host(src, tmp, dst, status[1:7]) is dst
    expected_scratch = np.full(22, 0xdead, dtype=np.uint16)
    expected_destination = expected_scratch.copy()
    expected_status = np.full(8, 0xa5, dtype=np.uint8)
    for row in range(2):
        for column in range(3):
            expected_status[1+row*3+column] = 0 if column+1 < 3 else 1
            for band in range(2):
                physical = 1+band*10+row*4+column
                expected_scratch[physical] = literal[(row*3+column)*2+band]
                expected_destination[physical] = literal[(row*3+column+1)*2+band] if column+1 < 3 else 0
    for actual, expected in ((source, saved_source), (scratch, expected_scratch),
                             (destination, expected_destination), (status, expected_status)):
        np.testing.assert_array_equal(actual, expected)
    import cugeo.raster as raster
    from cugeo.raster.io import sentinel2
    assert Path(raster.__file__).resolve().is_relative_to(prefix)
    assert Path(sentinel2.__file__).resolve().is_relative_to(prefix)
    capabilities = raster.diagnostics.capabilities()
    assert capabilities["extensions"]["sentinel2"] is selected
    with raster.open(tiff) as dataset:
        assert (dataset.width, dataset.height, dataset.count) == (1001,1001,3)
    with raster.open(safe) as product:
        assert isinstance(product, sentinel2.Sentinel2Product)
        reader = product.open_band("B02", resolution_metres=10)
    with reader:
        assert (reader.width, reader.height) == (12,6)
        assert reader.crs.to_epsg() == 32619
        assert reader.radiometry.conversion == sentinel2.Sentinel2Conversion(0.0001,-0.1)
    if not selected:
        from cugeo.raster.extensions.sentinel2.surface_reflectance import correction_workspace_bytes
        try:
            correction_workspace_bytes((2, 3))
        except raster.UnsupportedError as failure:
            assert failure.code == 2
        else:
            raise AssertionError("omitted processing returned success")
    for name, module in list(sys.modules.items()):
        if (name == "cugeo_raster_example" or name.startswith("cugeo.")) and getattr(module, "__file__", None):
            assert Path(module.__file__).resolve().is_relative_to(prefix), (name,module.__file__)
    mapped = {Path(line.split()[-1]).resolve() for line in Path("/proc/self/maps").read_text().splitlines()
              if "/libcugeo_raster.so" in line or "/libcugeo_proj.so" in line}
    assert mapped == {prefix/"lib/libcugeo_raster.so",prefix/"lib/libcugeo_proj.so"}, mapped
    assert not any("libcuda.so" in line for line in Path("/proc/self/maps").read_text().splitlines())
    layouts = {}
    for name in ("Raster", "Error"):
        kind = getattr(example,name)
        layouts[name] = {"size":ct.sizeof(kind),"align":ct.alignment(kind),
                         **{field:getattr(kind,field).offset for field,*_ in kind._fields_}}
    Path(report).write_text(json.dumps({"language":"python", "comparisons":sum(a.size for a in (source,scratch,destination,status)),
                                      "capabilities":capabilities,"layouts":layouts,"mapped":[str(p) for p in sorted(mapped)]})+"\n")


if __name__ == "__main__":
    main()
