# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Executable local examples: an analytic grid, or a fresh physical producer."""
import argparse
from pathlib import Path

import cupy as cp
import numpy as np
from warp import Destination, RegisteredGeolocationGrid, WarpSession


def generic(session, stream):
    image = cp.asarray(np.arange(35, dtype=np.float32).reshape(5, 7)-17)
    longitude, latitude = np.meshgrid(np.array([0., 3.5, 7.]), np.array([0., 2.5, 5.]))
    grid = RegisteredGeolocationGrid(longitude, latitude, (5, 7), (0., 0.), (3.5, 2.5),
        convention='pixel_corner')
    destination = Destination(7, 5, (0., 1., 0., 0., 0., 1.), 'EPSG:4326')
    result = session.warp_geolocation(image, grid, destination=destination)
    np.testing.assert_array_equal(result['nearest'].pixels.get(stream=stream), np.arange(35,dtype=np.float32).reshape(5,7)-17)
    return result


def physical(session, granule, datastrip, gipp, dem, geoid, band, destination):
    from physical.config import GridSteps, PhysicalConfiguration, PhysicalParameters
    from physical.model import PhysicalModel
    from physical.product import product_from_paths
    from physical.bands import band as band_info
    product = product_from_paths(granule, datastrip)
    config = PhysicalConfiguration(l1b_product=product.root, gipp_folder=gipp, dem=dem, geoid=geoid,
        steps=GridSteps(bands_10m=256., bands_20m=256., bands_60m=256.))
    with PhysicalModel.open(config, product=product) as model:
        product = model.product
        detector = product.granules[0].detector.removeprefix('D')
        model.plan(PhysicalParameters(detectors=(detector,), bands=(band,)))
        grid = model.compute(band, detector)
        source_shape = tuple(product.granules[0].size(band_info(band).resolution))
        registered = grid.registered_grid(grid.granules[0].granule_id, source_shape=source_shape)
        result = session.warp_geolocation(grid.granules[0].image_path, registered,
            destination=destination, source_nodata=0.)
    return grid, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('library', 'inverse-library', 'helper-library'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    stream = cp.cuda.Stream(non_blocking=True)
    with stream, WarpSession(library=a.library, inverse_library=a.inverse_library,
            helper_library=a.helper_library, stream=stream) as session:
        result = generic(session, stream)
    assert result['nearest'].pixels.shape == (5, 7)
    print('generic grid -> warp passed; result remains owned after close')


if __name__ == '__main__':
    main()
