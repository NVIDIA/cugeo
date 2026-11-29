# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable inverse-UTM controls and pinned independent height-cell oracle."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import struct

from ..paths import ROOT, SPDX_LINE_COMMENT

INPUTS = ROOT / 'tests/fixtures/utm_retained_inputs.json'
FIXTURE = ROOT / 'tests/fixtures/utm_retained.json'
HEADER = ROOT / 'tests/fixtures/utm_retained.cuh'
# The retained coordinates were captured on this machine architecture; PROJ's
# results depend on the host libm's rounding, which differs between them.
CAPTURE_PLATFORM = 'x86_64'


class Unavailable(RuntimeError):
    """An external resource or pinned reference runtime is unavailable."""


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected.split()):
        raise ValueError('unknown or missing fixture fields')


def inputs():
    seed = json.loads(INPUTS.read_text())
    _keys(seed, 'schema reference operation height_contract resources rows')
    if seed['schema'] != 'cugeo.proj.utm-retained-inputs' or seed['reference'] != {'proj': '9.4.0', 'gdal': '3.8.4'}:
        raise ValueError('unknown retained-input contract')
    if seed['operation'] != {'source_epsg': 32613, 'target_epsg': 4326, 'axis_order': 'traditional_xy'}:
        raise ValueError('unknown retained operation')
    _keys(seed['height_contract'], 'crs units raster coordinates interpolation rounding')
    if not all(isinstance(v, str) and v for v in seed['height_contract'].values()):
        raise ValueError('incomplete height contract')
    if not seed['resources'] or not seed['rows']:
        raise ValueError('empty retained inputs or resources')
    names = set()
    for resource in seed['resources']:
        _keys(resource, 'name sha256')
        if not re.fullmatch(r'N\d{2}W\d{3}\.hgt', resource['name']) or resource['name'] in names or not re.fullmatch('[0-9a-f]{64}', resource['sha256']):
            raise ValueError('invalid or duplicate HGT identity')
        names.add(resource['name'])
    for i, row in enumerate(seed['rows']):
        _keys(row, 'index name x y')
        if row['index'] != i or not isinstance(row['name'], str) or not row['name']:
            raise ValueError('invalid retained row identity')
        float.fromhex(row['x'])
        float.fromhex(row['y'])
    return seed


def load(path=FIXTURE):
    seed = inputs()
    value = json.loads(Path(path).read_text())
    _keys(value, 'schema inputs_sha256 population grid rows')
    if value['schema'] != 'cugeo.proj.utm-retained' or value['inputs_sha256'] != digest(INPUTS):
        raise ValueError('unknown fixture or mismatched retained inputs')
    if not isinstance(value['rows'], list) or len(value['rows']) != len(seed['rows']):
        raise ValueError('empty or incomplete retained population')
    _keys(value['grid'], 'transform width height nodata')
    grid = value['grid']
    if type(grid['nodata']) not in (int, float) or not math.isfinite(grid['nodata']):
        raise ValueError('invalid retained nodata value')
    transform = list(map(float.fromhex, grid['transform']))
    if len(transform) != 6 or not all(map(math.isfinite, transform)) or transform[1] <= 0 or transform[5] >= 0 or transform[2] or transform[4] or not all(type(grid[k]) is int and grid[k] > 1 for k in ['width','height']):
        raise ValueError('invalid retained raster grid')
    for original, row in zip(seed['rows'], value['rows']):
        _keys(row, 'index name x y status longitude latitude height')
        if any(row[k] != original[k] for k in original):
            raise ValueError('retained input population changed')
        if type(row['status']) is not int or row['status'] not in (0, 2, 3):
            raise ValueError('unknown row status')
        lon, lat = map(float.fromhex, [row['longitude'],row['latitude']])
        if (row['status'] == 0 and not (math.isfinite(lon) and math.isfinite(lat))) or (row['status'] != 0 and (math.isfinite(lon) or math.isfinite(lat))):
            raise ValueError('coordinate/status disagreement in fixture')
        _keys(row['height'], 'covered float32_bits')
        height = row['height']
        if type(height['covered']) is not bool or (not height['covered'] and height['float32_bits'] is not None):
            raise ValueError('invalid unavailable height')
        if height['covered'] and (row['status'] != 0 or not isinstance(height['float32_bits'], str) or not re.fullmatch('[0-9a-f]{8}', height['float32_bits']) or not math.isfinite(struct.unpack('!f',bytes.fromhex(height['float32_bits']))[0])):
            raise ValueError('invalid covered height cell')
    expected = dict(rows=len(value['rows']), successful=sum(r['status'] == 0 for r in value['rows']), covered=sum(r['height']['covered'] for r in value['rows']), unavailable=sum(not r['height']['covered'] for r in value['rows']))
    if value['population'] != expected or not expected['successful'] or not expected['covered'] or not expected['unavailable']:
        raise ValueError('incomplete coordinate/height classes')
    return value


def resources(directory):
    seed = inputs()
    missing, paths = [], []
    for resource in seed['resources']:
        path = Path(directory)/resource['name']
        if not path.is_file():
            missing.append(resource['name'])
        elif digest(path) != resource['sha256']:
            raise ValueError('HGT identity mismatch: '+resource['name'])
        paths.append(path)
    if missing:
        raise Unavailable('missing required HGT resources: '+', '.join(missing))
    return paths


def reference(directory):
    paths = resources(directory)
    try:
        from osgeo import gdal, osr
    except ImportError as error:
        raise Unavailable('GDAL 3.8.4 Python bindings required') from error
    if gdal.VersionInfo() != '3080400' or (osr.GetPROJVersionMajor(),osr.GetPROJVersionMinor(),osr.GetPROJVersionMicro()) != (9,4,0) or platform.machine() != CAPTURE_PLATFORM:
        raise Unavailable('pinned GDAL 3.8.4 / PROJ 9.4.0 reference runtime on '+CAPTURE_PLATFORM+' required')
    gdal.UseExceptions()
    osr.DontUseExceptions()
    dataset = gdal.BuildVRT('',list(map(str, paths)))
    if dataset is None:
        raise ValueError('HGT mosaic contains no raster')
    return dataset, gdal, osr


def neighborhood(dataset, longitude, latitude):
    """Return the GDAL pixel-centre bilinear neighborhood, or no coverage."""
    if not math.isfinite(longitude) or not math.isfinite(latitude):
        return None
    gt = dataset.GetGeoTransform()
    u, v = (longitude-gt[0])/gt[1]-.5, (latitude-gt[3])/gt[5]-.5
    if not (0 <= u < dataset.RasterXSize-1 and 0 <= v < dataset.RasterYSize-1):
        return None
    x, y = math.floor(u), math.floor(v)
    patch = dataset.ReadAsArray(x,y,2,2).astype('float64')
    nodata = dataset.GetRasterBand(1).GetNoDataValue()
    if any(not math.isfinite(float(z)) or z == nodata for z in patch.flat):
        return None
    return patch, u-x, v-y


def generate(directory):
    """Query pinned PROJ and certify Float32 cells from exact bilinear weights."""
    import numpy as np
    seed = inputs()
    dataset, _, osr = reference(directory)
    crs = []
    for epsg in [32613,4326]:
        s = osr.SpatialReference()
        s.ImportFromEPSG(epsg)
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        crs.append(s)
    operation = osr.CoordinateTransformation(*crs)
    rows = []
    for original in seed['rows']:
        x, y = map(float.fromhex,[original['x'],original['y']])
        lon, lat = (operation.TransformPoint(x,y)[:2] if math.isfinite(x) and math.isfinite(y) else (math.nan,math.nan))
        status = 2 if not (math.isfinite(x) and math.isfinite(y)) else (0 if math.isfinite(lon) and math.isfinite(lat) else 3)
        patch = neighborhood(dataset,lon,lat)
        bits = None
        if patch is not None:
            z, a, b = patch
            a, b = Fraction(a), Fraction(b)
            exact = sum(Fraction(float(z[j,i]))*(a if i else 1-a)*(b if j else 1-b) for j in range(2) for i in range(2))
            rounded = np.float32(float(exact))
            lo = (Fraction(float(np.nextafter(rounded,np.float32(-math.inf))))+Fraction(float(rounded)))/2
            hi = (Fraction(float(np.nextafter(rounded,np.float32(math.inf))))+Fraction(float(rounded)))/2
            if not lo < exact < hi:
                raise ValueError('undecided Float32 height rounding cell')
            bits = struct.pack('!f',rounded).hex()
        rows.append(dict(**original,status=status,longitude=lon.hex(),latitude=lat.hex(),height=dict(covered=patch is not None,float32_bits=bits)))
    population = dict(rows=len(rows),successful=sum(r['status']==0 for r in rows),covered=sum(r['height']['covered'] for r in rows),unavailable=sum(not r['height']['covered'] for r in rows))
    return dict(schema='cugeo.proj.utm-retained',inputs_sha256=digest(INPUTS),population=population,grid=dict(transform=[float(v).hex() for v in dataset.GetGeoTransform()],width=dataset.RasterXSize,height=dataset.RasterYSize,nodata=dataset.GetRasterBand(1).GetNoDataValue()),rows=rows)


def header_outputs():
    fixture = load()
    def literal(value):
        return {'nan':'NAN','inf':'INFINITY','-inf':'-INFINITY'}.get(value,value)
    rows = []
    for row in fixture['rows']:
        values = ', '.join(literal(row[k]) for k in ['x','y','longitude','latitude'])
        rows.append('  {'+values+', '+str(row['status'])+'},\n')
    text = SPDX_LINE_COMMENT + '// Generated by tools/generate.py; do not edit.\n'
    text += 'static constexpr const char* retained_fixture_sha256 = "'+digest(FIXTURE)+'";\n'
    text += 'static constexpr const char* retained_capture_platform = "'+CAPTURE_PLATFORM+'";\n'
    text += 'static const RetainedCase retained_cases[] = {\n'+''.join(rows)+'};\n'
    return {HEADER:text}
