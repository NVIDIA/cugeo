#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render and check sealed native geography cast captures for the SDK.

Reads authored SQL and frozen JSONL, checks them against the independent wire
encoder, and renders the packed-family SDK rows.
The offline check verifies the raw capture seals and the derived SDK rows.
"""

import argparse
import json
from pathlib import Path
import re
import runpy
import tempfile

import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'tests/fixtures/geography-casts'
SDK = ROOT / 'backends/cuda/tests/sdk/geography_cast.tsv'
RAW = ['geography-family-casts.sql', 'geography-family-casts.jsonl', 'independent.py',
       'extra.sql', 'extra.jsonl']


def rows():
    with tempfile.TemporaryDirectory(prefix='cugeo-geography-model-') as temporary:
        directory = Path(temporary)
        for name in RAW:
            (directory / name).write_bytes((DIRECTORY / name).read_bytes())
        model = runpy.run_path(str(directory / 'independent.py'))
    ewkb = model['ewkb']
    extra = {
        'point-zm': (1, 3, (181., 91., 2., 3.)),
        'point-m': (1, 2, (-0., -0., 7.)),
        'point-empty': (1, 1, (float('nan'),) * 3),
        'line-empty': (2, 2, ()),
        'polygon-empty-zm': (3, 3, ()),
        'line-z': (2, 1, ((380., -380., 3.), (-380., 380., -4.))),
        'polygon-m': (3, 2, (((181., 91., 2.), (183., 91., 3.), (183., 93., 4.),
                              (181., 93., 5.), (181., 91., 2.)),)),
    }
    crs = {'default': 0, 'wgs84': 4326, 'nad83': 4269}
    values = []
    for stem in ['geography-family-casts', 'extra']:
        text = (DIRECTORY / f'{stem}.sql').read_text()
        wkts = dict(re.findall(r"\('([^']+)',\s*'([^']+)'::geometry\)", text))
        wkts['null-line'] = None
        captured = [json.loads(line) for line in (DIRECTORY / f'{stem}.jsonl').read_text().splitlines()]
        if not captured or len({(r['id'], r['crs_label']) for r in captured}) != len(captured):
            raise ValueError('empty or duplicate capture rows')
        for row in captured:
            name, label = row['id'], row['crs_label']
            if stem == 'extra':
                geometry, srid = extra[name], crs[label]
                if row['input'] != ewkb(geometry, srid).hex() or row['result'] != ewkb(geometry, srid or 4326, True).hex():
                    raise ValueError(f'{name}/{label}: independent wire model mismatch')
            wkt = wkts[name]
            if wkt is None or wkt.split()[0] in {'POINT', 'LINESTRING', 'POLYGON', 'MULTIPOINT', 'MULTILINESTRING', 'MULTIPOLYGON'}:
                values.append({**row, 'wkt': wkt, 'srid': crs[label]})
    return values


def rendered():
    values = rows()
    table = ''.join('\t'.join([r['id'], r['crs_label'], str(r['srid']), r['input'] or 'NULL',
                               r['result'] or 'NULL', r['wkt'] or 'NULL']) + '\n' for r in values)
    return table.encode()


def check():
    oracle_manifest.check(DIRECTORY, json.loads((DIRECTORY / 'manifest.json').read_bytes()))
    if SDK.read_bytes() != rendered():
        raise ValueError('SDK projection differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['render', 'check'])
    args = parser.parse_args()
    if args.command == 'check':
        check()
    else:
        oracle_manifest.check(DIRECTORY, json.loads((DIRECTORY / 'manifest.json').read_bytes()))
        SDK.write_bytes(rendered())
    print('PASS geography cast capture, model and SDK projection')


if __name__ == '__main__':
    main()
