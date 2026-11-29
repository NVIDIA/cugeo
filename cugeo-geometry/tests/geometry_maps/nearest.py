# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored nearest containers and exact native invariants, with independent reference bands."""

from collections import Counter
import json
import math
from pathlib import Path

from geometry_maps.oracle import checked

DIRECTORY = Path(__file__).resolve().parents[1] / 'fixtures/eager-nearest'


def captures():
    manifest = json.loads((DIRECTORY / 'manifest.json').read_text())
    from oracle_manifest import check

    check(DIRECTORY, manifest, inputs=tuple(manifest['input_sha256']))
    containers = json.loads(checked(DIRECTORY, 'containers.json', manifest))
    if containers['identity']['components'] != {
            'geopandas': '1.1.4', 'pandas': '3.0.3', 'shapely': '2.1.2', 'pyarrow': '25.0.1'}:
        raise ValueError('unrecognized nearest container reference')
    cases = json.loads(checked(DIRECTORY, 'cases.json', manifest))['cases']
    metrics = [json.loads(line) for line in checked(DIRECTORY, 'metric.jsonl', manifest).splitlines()]
    if not containers['matrix'] or not containers['postgis_comparisons'] or not cases:
        raise ValueError('empty nearest capture')
    if {c['name'] for c in cases} != {m['name'] for m in metrics} or len(cases) != len(metrics):
        raise ValueError('incomplete nearest metrics')
    metrics = {m['name']: m for m in metrics}
    for case in cases:
        metric = metrics[case['name']]
        if metric['status'] != 0 or len(metric['pairs']) != len(case['q']) * len(case['t']):
            raise ValueError('incomplete native metric capture')
    return containers, cases, metrics


def frame(snapshot):
    """Reconstruct copied inputs without evaluating spatial operations."""
    import geopandas as gp
    import pandas as pd
    import shapely

    columns = {}
    for i, (name, dtype) in enumerate(zip(snapshot['columns'], snapshot['dtypes'])):
        values = [row[i] for row in snapshot['rows']]
        if dtype == 'geometry':
            columns[name] = gp.GeoSeries(
                [None if v is None else shapely.from_wkb(bytes.fromhex(v['wkb'])) for v in values],
                crs=snapshot['geometry_crs'][name]).array
        else:
            columns[name] = pd.array(values, dtype=dtype)
    return gp.GeoDataFrame(columns, geometry=snapshot['active'], crs=snapshot['crs'],
                           index=pd.Index(snapshot['index'], name=snapshot['index_names'][0]))


def snapshot(value):
    """Copy complete public exports, retaining exact nullable payload and WKB."""
    import pandas as pd
    import shapely

    def scalar(v):
        if isinstance(v, shapely.Geometry):
            return {'wkb': v.wkb_hex}
        if v is None or v is pd.NA or isinstance(v, float) and math.isnan(v):
            return None
        return v.item() if hasattr(v, 'item') else v
    return {
        'columns': list(value.columns), 'active': value.active_geometry_name,
        'crs': str(value.crs), 'geometry_crs': {
            n: str(value[n].crs) for n in value if str(value[n].dtype) == 'geometry'},
        'index_names': list(value.index.names), 'index': [scalar(v) for v in value.index],
        'rows': [[scalar(v) for v in row] for row in value.itertuples(index=False, name=None)],
    }


def compare_full(actual, expected, distance='distance', occurrence='lp'):
    from pyproj import CRS

    def crs(value):
        return None if value in (None, 'None') else CRS.from_user_input(value)
    assert crs(actual['crs']) == crs(expected['crs']), 'active source CRS'
    assert actual['geometry_crs'].keys() == expected['geometry_crs'].keys()
    for name, value in expected['geometry_crs'].items():
        assert crs(actual['geometry_crs'][name]) == crs(value), name
    for key in ('columns', 'active', 'index_names'):
        assert actual[key] == expected[key], (key, actual[key], expected[key])
    assert len(actual['index']) == len(actual['rows'])
    assert len(expected['index']) == len(expected['rows'])
    if occurrence in expected['columns']:
        at = expected['columns'].index(occurrence)
        assert [r[at] for r in actual['rows']] == [r[at] for r in expected['rows']], 'left order'
    d = expected['columns'].index(distance) if distance in expected['columns'] else None
    def bag(record):
        return Counter((label, *((json.dumps(v, sort_keys=True) if isinstance(v, dict) else v) for i, v in enumerate(row) if i != d))
                       for label, row in zip(record['index'], record['rows']))
    assert bag(actual) == bag(expected), 'complete occurrence/payload/geometry bag'
    if d is not None:
        def distances(record):
            return sorted((row[d] for row in record['rows'] if row[d] is not None))
        a, b = distances(actual), distances(expected)
        assert len(a) == len(b), 'distance missingness'
        assert all(abs(x - y) <= 2**-45 * max(abs(x), abs(y)) + 2**-510 for x, y in zip(a, b))
        # Associate each distance with its complete row, including missingness.
        def keyed(record):
            out = {}
            for label, row in zip(record['index'], record['rows']):
                key = (label, *((json.dumps(v, sort_keys=True) if isinstance(v, dict) else v) for i, v in enumerate(row) if i != d))
                out.setdefault(key, []).append(row[d])
            return out
        for key, values in keyed(expected).items():
            observed = keyed(actual)[key]
            assert sum(v is None for v in values) == sum(v is None for v in observed)
            a, b = sorted(v for v in values if v is not None), sorted(v for v in observed if v is not None)
            assert all(abs(x-y) <= 2**-45 * max(abs(x), abs(y)) + 2**-510 for x, y in zip(a, b))


def native_expected(case, metric, cutoff):
    pairs = []
    reference = {(p['q'], p['t']): p for p in case['reference_distances']}
    for q in range(len(case['q'])):
        finite = [(t, float.fromhex(d)) for i, t, valid, d in metric['pairs'] if i == q and valid]
        if finite:
            minimum = min(d for _, d in finite)
            if cutoff is None or minimum <= cutoff:
                pairs.extend((q, t, d) for t, d in finite if d == minimum)
        elif any(p['present'] for (i, _), p in reference.items() if i == q):
            if cutoff is None or cutoff >= float.fromhex('0x1.fffffep+127'):
                return None
    return pairs


def compare_native(case, metric, observed, cutoff, how):
    """Require exact native membership and distance, then qualify independent reference bands."""
    expected = native_expected(case, metric, cutoff)
    assert expected is not None, 'demanded unresolved distance must refuse'
    if how == 'left':
        expected = [p for q in range(len(case['q']))
                    for p in ([p for p in expected if p[0] == q] or [(q, None, None)])]
    assert Counter(observed) == Counter(expected), 'native exact minimum/occurrence/cutoff bag'
    reference = {(p['q'], p['t']): p for p in case['reference_distances']}
    for q, t, distance in observed:
        if t is None:
            continue
        r = reference[q, t]
        minimum = min(float.fromhex(p['distance']) for p in reference.values() if p['q'] == q and p['present'])
        band = float.fromhex(r['band'])
        value = float.fromhex(r['distance'])
        assert r['present'] and abs(value - minimum) <= band
        assert cutoff is None or value - cutoff <= band
        assert abs(distance - value) <= band
