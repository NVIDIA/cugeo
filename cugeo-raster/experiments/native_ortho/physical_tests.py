# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native invalid-resource and full-domain controls."""
import argparse
import ctypes as C
import json
from pathlib import Path
import tempfile

from physical.config import GridSteps, PhysicalParameters
from physical.grids import validate_source_coverage
from physical.native import Native
from physical.errors import Sen2VMInputError


def reject(kind, action, status=None):
    try:
        action()
    except kind as error:
        if status is not None:assert error.status==status
        return
    raise AssertionError('invalid physical input accepted')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--workload',type=Path,required=True)
    p.add_argument('--bad-geoid',type=Path,required=True)
    p.add_argument('--valid-geoid',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    native=Native(a.library)
    case=json.loads(a.workload.read_text())['cases'][0]
    base=dict(product=case['granule'],datastrip=case['datastrip'],gipp=case['gipp'],dem=case['dem'],geoid=str(a.valid_geoid),steps=[256.,256.,256.],auto_gipp_selection=True,use_refining=True,deactivate_ins_raw_shift=False,max_samples_per_chunk=65536)
    def opened(**changes):
        owner=C.c_void_p()
        try:native.json_call('open',{**base,**changes},after=(C.byref(owner),))
        finally:
            if owner.value:native.call('close',C.byref(owner))
    reject(Sen2VMInputError,lambda:opened(geoid=str(a.bad_geoid)),1)
    reject(Sen2VMInputError,lambda:opened(geoid=str(a.bad_geoid.with_name('absent.tif'))),1)
    with tempfile.TemporaryDirectory() as directory:
        reject(Sen2VMInputError,lambda:opened(dem=directory),1)
        (Path(directory)/'N44W093.hgt').write_bytes(b'\x00\x00')
        reject(Sen2VMInputError,lambda:opened(dem=directory),1)
    with tempfile.TemporaryDirectory() as directory:
        tile=Path(directory)/'N00E000.hgt'
        with tile.open('wb') as f:f.truncate(1201*1201*2)
        owner=C.c_void_p()
        native.json_call('open',{**base,'dem':directory},after=(C.byref(owner),))
        try:
            reject(Sen2VMInputError,lambda:native.json_call('plan',dict(bands=['B02'],detectors=[case['id'].split('_')[-2][1:]]),owner),1)
        finally:native.call('close',C.byref(owner))
    reject(ValueError,lambda:validate_source_coverage([-127.5,1.,256.,256.],(10,11),(2304,2552)))
    reject(ValueError,lambda:GridSteps(bands_10m=float('nan'),bands_20m=256.,bands_60m=256.))
    reject(ValueError,lambda:PhysicalParameters(detectors=('04',),bands=()))
    reject(ValueError,lambda:PhysicalParameters(detectors=('04',),bands=('B02','B02')))
    controls=['nonfinite geoid nodes','missing geoid','missing HGT population','truncated HGT extent','missing required terrain cell','lost preceding-row coverage','nonfinite step','empty bands','duplicate bands']
    a.output.write_text(json.dumps(dict(passed=True,controls=controls,classification='native invalid/missing resource and lattice controls; independent of capability-gap tests'),indent=2)+'\n')
    print('PASS',len(controls),'invalid resource/domain controls')


if __name__=='__main__':main()
