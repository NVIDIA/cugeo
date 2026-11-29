# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installed Python physical preparation and four-node CUDA consumer."""
import json
import os
from pathlib import Path
import sys
import cugeo.raster as raster
from cugeo.raster.errors import CugeoRasterError
from cugeo.raster.extensions.sentinel2 import PhysicalModel


def main():
    assert len(sys.argv) == 11
    assert "libcugeo_sentinel2_physical" not in Path("/proc/self/maps").read_text()
    available = raster.diagnostics.capabilities()
    with raster.open(sys.argv[10]) as catalog:
        assert catalog.level == "L1B" and catalog.bands
        with catalog.open_band("B02") as image:
            assert image.metadata.georeference.transform is None
    assert "libcugeo_sentinel2_physical" not in Path("/proc/self/maps").read_text()
    model_settings = json.loads(sys.argv[1])
    if sys.argv[9] == "missing":
        try:
            PhysicalModel(model_settings)
        except CugeoRasterError as failure:
            assert failure.code == 2
        else:
            raise AssertionError("missing optional artifact accepted")
        report = dict(language="python", unsupported=True)
    else:
        assert sys.argv[9] == "produce"
        import cupy as cp
        cp.cuda.Device(0).use()
        band = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")[int(sys.argv[2])]
        options = dict(granule=int(sys.argv[3]), offsets=tuple(map(float, sys.argv[4:6])), steps=tuple(map(float, sys.argv[6:8])))
        model = PhysicalModel(model_settings)
        inspection = model.info
        try:
            model.direct_grid(band, shape=(2, 0), **options)
        except ValueError:
            pass
        else:
            raise AssertionError("empty grid accepted")
        grid = model.direct_grid(band, shape=(2, 2), **options)
        model.close(); model.close()
        grid.wait()
        assert grid.query()
        fields = grid.arrays()
        values = cp.stack(fields[:3]).get().reshape(3, 4).tolist()
        status = fields[3].get().reshape(4).tolist()
        registration = grid.metadata
        grid.close(); grid.close()
        report = dict(language="python", inspection=inspection, shape=[2, 2], values=values, status=status,
                      model_closed_before_readback=True, invalid_grid_type="ValueError",
                      offsets=registration["offsets"], steps=registration["steps"], convention=registration["convention"], module_origin=raster.__file__)
    prefix = Path(os.environ["CUGEO_RASTER_PREFIX"]).resolve()
    origins = {name: str(Path(module.__file__).resolve()) for name, module in sys.modules.items()
               if name.startswith("cugeo.") and getattr(module, "__file__", None)}
    assert origins and all(Path(path).is_relative_to(prefix) for path in origins.values())
    products = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                       if "libcugeo_" in line})
    assert products and all(Path(path).is_relative_to(prefix) for path in products)
    report.update(module_origins=origins, mapped_products=products,
                  processing=available["extensions"]["sentinel2"], ordinary_open_without_physical=True)
    with Path(sys.argv[8]).open("x") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
