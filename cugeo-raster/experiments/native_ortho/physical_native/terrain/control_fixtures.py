# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand independent terrain fixtures from an immutable Python control tree.

This process imports only the supplied control package and writes full height,
max-tree and physical-node arrays. Candidate runtime never imports this file.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-root', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    assert not args.output.exists(), 'use fresh independent fixtures'
    sys.path.insert(0, str(args.control_root.resolve()))
    import cupy as cp
    import numpy as np
    import physical.model as implementation
    from physical.config import GridSteps, PhysicalConfiguration, PhysicalParameters
    from physical.product import product_from_paths
    assert Path(implementation.__file__).resolve().is_relative_to(args.control_root.resolve())
    args.output.mkdir(parents=True)
    cases = json.loads(args.workload.read_text())['cases']
    if not args.all:
        cases = [cases[0], next(c for c in cases if c['id'].startswith('S2C'))]
    records = []
    stream = cp.cuda.Stream(non_blocking=True)
    for case_index, case in enumerate(cases):
        product = product_from_paths(Path(case['granule']), Path(case['datastrip']))
        detector = product.granules[0].detector.removeprefix('D')
        config = PhysicalConfiguration(l1b_product=product.root, gipp_folder=Path(case['gipp']),
            dem=Path(case['dem']), geoid=Path(case['geoid']),
            steps=GridSteps(bands_10m=256., bands_20m=256., bands_60m=256.))
        bands = tuple(case['bands']) if args.all else ('B01', 'B02', 'B12')
        model = implementation.PhysicalModel.open(config, product=product, max_samples_per_chunk=65536)
        model.plan(PhysicalParameters(detectors=(detector,), bands=bands))
        region = model._regions[detector][0]
        with stream:
            atlas, _ = model._detector_atlas(detector)
            stream.synchronize()
            folder = args.output / str(case_index)
            folder.mkdir()
            for name, array in [('heights', atlas.heights), ('trees', atlas.maxima), ('metadata', atlas.metadata)]:
                cp.asnumpy(array).astype('<f8').tofile(folder / (name+'.bin'))
            for band in bands:
                detail = model._plan._details[(band, detector)]
                sensor, positions, matrices = model._row_geometry(detail)
                rows = np.concatenate([positions, matrices.reshape(-1,9)], axis=1)
                pixels = detail.labels.sensor_pixels()
                output = model.compute(band,detector)
                stream.synchronize()
                for name, value in [('rows',rows),('raw',sensor.line_of_sight.raw),('pixels',pixels),('values',cp.asnumpy(output.values))]:
                    np.asarray(value,dtype='<f8').tofile(folder/(band+'-'+name+'.bin'))
                records.append(dict(case_index=case_index,id=case['id'],band=band,dem=case['dem'],geoid=case['geoid'],region=list(region),rows=len(rows),columns=len(pixels),raw=len(sensor.line_of_sight.raw)))
        model.close()
    sources={str(p.relative_to(args.control_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.control_root.glob('physical/**/*.py'))}
    result=dict(oracle='immutable independent Python physical control',control_root=str(args.control_root),sources=sources,records=records)
    (args.output/'CONTROL.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.output/'CONTROL.tsv').write_text(''.join('\t'.join(map(str, [r['case_index'], r['band'], r['dem'], r['geoid'], *r['region'], r['rows'], r['columns']]))+'\n' for r in records))
    print(json.dumps(dict(passed=True,descriptors=len(records),nodes=sum(r['rows']*r['columns'] for r in records))))


if __name__ == '__main__':
    main()
