#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate or check stored eager geometry family and coordinate-count answers.

Generation uses GeoPandas on pinned SQL inputs. Check and load verify stored
answers and the native measures used as inputs.
"""
import argparse
import json
from pathlib import Path

import oracle_manifest as manifests
import manifest_cases

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'tests/fixtures/eager-geometry-info'
SOURCE = 'crates/execution/tests/fixtures/geometry-functions'
INPUTS = tuple(f'{SOURCE}/{name}' for name in ('shapes.parquet', 'measures.tsv'))
PROFILES = {'point': [1, 4, 15, 19, 1, 4, 15, 1, 19],
            'polygonal': [7, 8, 9, 12, 13, 14, 15, 20, 12]}
MEMBERS = ('geom_type', 'count_coordinates')


def manifest_sets():
    return {DIRECTORY: {'cases': [f'{profile}-{member}' for profile in PROFILES for member in MEMBERS]}}


def inputs():
    import pyarrow.parquet as pq

    directory = ROOT / SOURCE
    manifest = json.loads((directory / 'manifest.json').read_bytes())
    manifests.check_identity(manifest['reference'])
    for name in ('shapes.parquet', 'measures.tsv'):
        if manifests.digest((directory / name).read_bytes()) != manifest['sha256'][name]:
            raise ValueError(f'geometry info input differs: {name}')
    rows = {row['id']: row['geom'] for row in pq.read_table(directory / 'shapes.parquet', columns=['id', 'geom']).to_pylist()}
    native = {int(row[0]): row[1:3] for line in (directory / 'measures.tsv').read_text().splitlines()
              if (row := line.split('\t'))}
    return rows, native


def load():
    manifest_cases.check(DIRECTORY / 'manifest.json', manifest_sets()[DIRECTORY])
    manifest = json.loads((DIRECTORY / 'manifest.json').read_bytes())
    def identity(value):
        if manifests._identity(value) or value.get('geopandas') != '1.1.4' or value.get('pandas') != '3.0.3':
            raise ValueError('unrecognized geometry info container reference')
    manifests.check(DIRECTORY, manifest, identity=identity, inputs=INPUTS)
    saved = json.loads((DIRECTORY / 'answers.json').read_bytes())
    if (saved['profiles'] != PROFILES or set(saved['answers']) != set(PROFILES)
            or any(set(values) != set(MEMBERS) for values in saved['answers'].values())):
        raise ValueError('geometry info profiles differ')
    inputs()
    return saved['answers']


def generate():
    import geopandas as gpd
    import pandas as pd
    import shapely
    import pyarrow as pa
    import numpy as np

    if (gpd.__version__, pd.__version__, shapely.__version__, pa.__version__) != ('1.1.4', '3.0.3', '2.1.2', '25.0.1'):
        raise ValueError('geometry info reference versions differ')
    rows, native = inputs()
    answers = {}
    for profile, ids in PROFILES.items():
        series = gpd.GeoSeries.from_wkb([rows[i] for i in ids], name='shape')
        answers[profile] = {}
        for member in MEMBERS:
            result = getattr(series, member)
            result = result() if callable(result) else result
            values = [None if pd.isna(value) else value for value in result.tolist()]
            expected = [(None if native[i][1] == '\\N' else native[i][1][3:]) if member == 'geom_type'
                        else (0 if native[i][0] == '\\N' else int(native[i][0])) for i in ids]
            if values != expected:
                raise ValueError(f'container and geometry references disagree: {profile} {member}')
            empty = getattr(series.iloc[:0], member)
            empty = empty() if callable(empty) else empty
            missing = getattr(series[series.isna()], member)
            missing = missing() if callable(missing) else missing
            frame = gpd.GeoDataFrame({'shape': series}, geometry='shape')
            delegated = getattr(frame, member)
            delegated = delegated() if callable(delegated) else delegated
            pd.testing.assert_series_equal(result, delegated)
            answers[profile][member] = dict(values=values, dtype=str(result.dtype),
                                            empty_dtype=str(empty.dtype), missing_dtype=str(missing.dtype), name=result.name)
    DIRECTORY.mkdir(exist_ok=True)
    files = {'answers.json': (json.dumps(dict(profiles=PROFILES, answers=answers), indent=1) + '\n').encode()}
    for name, data in files.items():
        (DIRECTORY / name).write_bytes(data)
    manifest = dict(generator='tools/eager_geometry_info_fixture.py', cases=manifest_sets()[DIRECTORY]['cases'],
                    reference=dict(geopandas=gpd.__version__, pandas=pd.__version__, shapely=shapely.__version__,
                                   geos=shapely.geos_version_string, numpy=np.__version__, pyarrow=pa.__version__,
                                   artifacts={p.name: manifests.digest(p.read_bytes()) for p in
                                              [Path(shapely.lib.__file__), *sorted(
                                                  (Path(shapely.__file__).parent.parent / 'shapely.libs').glob('*'))]
                                              if p.is_file()}),
                    sha256=manifests.digests(files), input_sha256=manifests.input_digests(INPUTS))
    (DIRECTORY / 'manifest.json').write_bytes(manifests.encode(manifest))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('generate', 'check'))
    args = parser.parse_args()
    if args.mode == 'generate':
        generate()
    print(f'geometry info: {len(load())} profiles checked offline')
