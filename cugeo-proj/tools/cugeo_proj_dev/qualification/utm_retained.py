# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand production inverse-UTM height regression and reference generation.

Missing external HGT/reference/CUDA capabilities print SKIP and exit 77.
Malformed fixtures, wrong resource hashes, empty comparisons and numerical
disagreements fail. Expected coordinates/heights are generated only with the
pinned independent GDAL/PROJ runtime, never from the CUDA outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from ..oracle import utm_retained as oracle


def height_check(directory, harness, fixture_path=oracle.FIXTURE):
    fixture = oracle.load(fixture_path)
    regenerated = oracle.generate(directory)
    if fixture != regenerated:
        raise ValueError('pinned independent oracle differs from retained fixture')
    dataset, _, _ = oracle.reference(directory)
    grid = dict(transform=[float(v).hex() for v in dataset.GetGeoTransform()],width=dataset.RasterXSize,height=dataset.RasterYSize,nodata=dataset.GetRasterBand(1).GetNoDataValue())
    if grid != fixture['grid']:
        raise ValueError('retained HGT grid identity mismatch')
    try:
        import cupy as cp
        import numpy as np
        from cupyx.scipy.ndimage import map_coordinates
    except ImportError as error:
        raise oracle.Unavailable('CuPy interpolation provider required') from error
    if not Path(harness).is_file():
        raise oracle.Unavailable('build cugeo_proj_utm_numerics before the resource check')
    completed = subprocess.run([str(Path(harness).resolve()),'--retained'],capture_output=True,text=True)
    if completed.returncode == 77:
        raise oracle.Unavailable('CUDA harness unavailable: '+completed.stdout.strip())
    if completed.returncode:
        raise ValueError('production coordinate/status harness failed:\n'+completed.stdout+completed.stderr)
    metadata, summaries, rows = [], [], {}
    for line in completed.stdout.splitlines():
        if line.startswith('UTM_RETAINED '):
            metadata.append(line.split())
        elif line.startswith('UTM_ROW '):
            fields = line.split()
            if len(fields) != 6:
                raise ValueError('malformed production row')
            _, index, mode, status, longitude, latitude = fields
            key = (int(index),int(mode))
            if key in rows:
                raise ValueError('duplicate production row')
            rows[key] = (int(status),float.fromhex(longitude),float.fromhex(latitude))
        elif line.startswith('RETAINED '):
            summaries.append(line)
        else:
            raise ValueError('unrecognized production harness output')
    if len(metadata) != 1 or metadata[0] != ['UTM_RETAINED',oracle.digest(fixture_path),'9.4.0','1',str(len(fixture['rows']))]:
        raise ValueError('fixture/runtime/profile identity mismatch in production harness')
    expected_keys = {(r['index'],m) for r in fixture['rows'] for m in [0,1]}
    if set(rows) != expected_keys:
        raise ValueError('incomplete or unknown production row population')
    successful = fixture['population']['successful']*2
    rejected = (len(fixture['rows'])-fixture['population']['successful'])*2
    if summaries != [f'RETAINED coordinates={successful} rejected={rejected} providers=2']:
        raise ValueError('missing or unknown coordinate/status summary')
    covered, unavailable, failures = [0,0], [0,0], []
    for expected in fixture['rows']:
        for mode in [0,1]:
            status, lon, lat = rows[expected['index'],mode]
            if status != expected['status']:
                raise ValueError('production status disagreement')
            patch = oracle.neighborhood(dataset,lon,lat)
            if (patch is not None) != expected['height']['covered']:
                raise ValueError('height coverage disagreement at row '+str(expected['index']))
            if patch is None:
                unavailable[mode] += 1
                continue
            z, x, y = patch
            # This is the interpolation provider used by the independent raster
            # geometry oracle; only the necessary 2x2 neighborhood is transferred.
            value = map_coordinates(cp.asarray(z),cp.asarray([[y],[x]],dtype=cp.float64),order=1,prefilter=False,mode='constant',cval=cp.nan)
            bits = format(int(cp.asnumpy(value.astype(cp.float32)).view(np.uint32)[0]),'08x')
            covered[mode] += 1
            if bits != expected['height']['float32_bits']:
                failures.append(dict(index=expected['index'],mode=mode,expected=expected['height']['float32_bits'],actual=bits))
    if not all(covered) or not all(unavailable):
        raise ValueError('empty retained height/coverage comparison')
    report = dict(rows=len(fixture['rows']),covered=covered,unavailable=unavailable,failures=failures)
    print(json.dumps(report))
    if failures:
        raise ValueError('retained Float32 height disagreements')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['generate','check'])
    parser.add_argument('--dem-directory',type=Path,required=True)
    parser.add_argument('--harness',type=Path,help='cugeo_proj_utm_numerics built by tools/test-gpu.sh')
    parser.add_argument('--fixture',type=Path,default=oracle.FIXTURE)
    parser.add_argument('--check',action='store_true',help='compare generation without writing')
    args = parser.parse_args(argv)
    try:
        if args.action == 'generate':
            value = oracle.generate(args.dem_directory)
            text = json.dumps(value,indent=2)+'\n'
            if args.check:
                if args.fixture.read_text() != text:
                    raise ValueError('stale retained coordinate/height fixture')
            else:
                args.fixture.write_text(text)
            print(json.dumps(value['population']))
        else:
            if args.harness is None:
                parser.error('check requires --harness')
            height_check(args.dem_directory,args.harness,args.fixture)
    except oracle.Unavailable as error:
        print('SKIP '+str(error))
        return 77
    except (ValueError,KeyError,TypeError,OSError,json.JSONDecodeError) as error:
        print('FAIL '+str(error))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
