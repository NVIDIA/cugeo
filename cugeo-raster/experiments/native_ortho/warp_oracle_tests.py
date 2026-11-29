# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand generic-grid comparisons against independently generated TIFFs.

The supplied manifest owns the GDAL version, input/reference hashes and cases.
Native cuGeo reads the retained TIFFs; no GDAL is imported by this runtime.
A known reference discrepancy is still a failing report and nonzero exit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools
from cugeo import raster
from warp import RegisteredGeolocationGrid, Destination, WarpSession


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','library','inverse-library','helper-library','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    assert manifest['oracle'].startswith('GDAL 3.8.4') and manifest['cases']
    assert hashlib.sha256(Path(manifest['generator']).read_bytes()).hexdigest()==manifest['generator_sha256']
    stream=cp.cuda.Stream(non_blocking=True)
    def read(path,band=1):
        with raster.open(path) as image:
            return image.read(band)
    records=[]
    inputs={}
    def pin(path):
        inputs[str(path)]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with stream, WarpSession(library=a.library,inverse_library=a.inverse_library,
            helper_library=a.helper_library,stream=stream) as session:
        for case in manifest['cases']:
            for path in (case['source'],case['geolocation']):
                pin(path)
            image=cp.asarray(read(case['source']))
            grid=RegisteredGeolocationGrid(read(case['geolocation'],1),read(case['geolocation'],2),
                tuple(case['source_shape']),(case['pixel_offset'],case['line_offset']),
                (case['pixel_step'],case['line_step']),convention='pixel_center')
            d=case['destination']
            result=session.warp_geolocation(image,grid,destination=Destination(d['width'],d['height'],tuple(d['geotransform']),d['crs']),source_nodata=case['nodata'])
            for mode,key in (('nearest','near'),('bilinear','bilinear')):
                expected_path=case['outputs'][key]['file'];pin(expected_path)
                assert inputs[str(expected_path)]==case['outputs'][key]['sha256']
                expected=read(expected_path)
                actual=result[mode].pixels.get(stream=stream)
                valid=cp.unpackbits(result[mode].validity,bitorder='little')[:actual.size].get(stream=stream).reshape(actual.shape).astype(bool)
                difference=np.abs(actual.astype(float)-expected.astype(float))
                tolerance=0. if mode=='nearest' else .01
                masks=int(np.count_nonzero(valid!=(expected!=case['nodata'])))
                over=int(np.count_nonzero(difference>tolerance))
                records.append(dict(case=case['case'],mode=mode,pixels=actual.size,mask_mismatches=masks,
                    over_tolerance=over,maximum_difference_dn=float(difference.max()),passed=masks==over==0))
    report=dict(passed=all(r['passed'] for r in records),records=records,manifest=str(a.manifest),
        manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),inputs_sha256=inputs)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],'independent reference discrepancy; retained report identifies every case'


if __name__=='__main__':
    main()
    release_cupy_pools()
