# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand full-pixel external-grid warp oracle; GDAL runs only here."""
import argparse
import json
from pathlib import Path
import numpy as np
import full


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True)
    a = p.parse_args()
    run = json.loads((a.output/'WARP-RUN.json').read_text())
    manifest = json.loads(a.references.read_text())
    cases = {c['id']:c for c in manifest['cases']}
    expected = {(c['id'],b) for c in manifest['cases'] for b in c['bands']}
    actual = [(j['case'],j['band']) for j in run['jobs']]
    assert run['complete'] and len(actual)==len(expected)==manifest['total_descriptors'] and set(actual)==expected
    records = []
    for job in run['jobs']:
        ref = cases[job['case']]['bands'][job['band']]
        assert full.sha(job['external_grid'])==job['external_grid_sha256']==ref['grid_npz_sha256']
        assert full.sha(job['source'])==job['packet']['source_sha256']
        out = a.output/'epoch-0'/f"job-{job['index']:03}"
        for engine in ('reference','sen2vm'):
            for mode in ('near','bilinear'):
                path = Path(cases[job['case']]['case'])/engine/f"{job['band']}-{mode}.tif"
                assert full.sha(path)==ref['outputs'][engine][mode]['sha256']
        d = job['packet']['destination']
        full.write(out,d)
        comparison = full.compare(Path(cases[job['case']]['case']),job['band'],out,d)
        assert comparison['complete'] and comparison['passed']
        sums=[]
        for mode in ('nearest','bilinear'):
            pixels=np.load(out/(mode+'.npy'),mmap_mode='r')
            status=np.load(out/(mode+'-status.npy'),mmap_mode='r')
            bits=np.load(out/(mode+'-validity.npy'),mmap_mode='r')
            sums.extend((int(np.sum(pixels.view(np.uint32),dtype=np.uint64)),int(np.sum(status,dtype=np.uint64)),int(np.sum(np.unpackbits(bits,bitorder='little')[:pixels.size],dtype=np.uint64))))
        assert sums==run['downstream_digests'][job['index']]
        receipt=run['receipts'][job['index']]
        assert sum(receipt['inverse_status_counts'])==d['width']*d['height'] and not any(receipt['inverse_status_counts'][i] for i in (2,3,4,5,6))
        records.append(dict(case=job['case'],band=job['band'],comparison=comparison))
        full.save(a.output/'WARP-CHECK.json',dict(complete=False,passed=True,jobs=records))
        print(job['case'],job['band'],'full pixels/masks pass',flush=True)
    full.save(a.output/'WARP-CHECK.json',dict(complete=True,passed=True,jobs=records,
        pixel_comparisons=sum(r['pixels'] for j in records for r in j['comparison']['records']),
        maximum_bilinear_dn=max(r['maximum_difference_dn'] for j in records for r in j['comparison']['records'] if r['filter']=='bilinear')))


if __name__ == '__main__':
    main()
