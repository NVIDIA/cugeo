# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored container observations composed with independent occurrence-pair answers."""

import hashlib
import json
from pathlib import Path
import struct

from geometry_maps.oracle import checked

DIRECTORY = Path(__file__).resolve().parents[1] / 'fixtures/eager-sjoin'
PAIRS = Path(__file__).resolve().parents[2] / 'crates/execution/tests/fixtures/materialized-joins'


def signature(left, right, options):
    def frame(value):
        return {
            'columns': [(name, str(value[name].dtype)) for name in value.columns],
            'active': value.active_geometry_name,
            'geometry': {name: {'wkb': [v if isinstance(v, str) else None for v in value[name].to_wkb(hex=True)],
                                'crs': None if value[name].crs is None else value[name].crs.to_json()}
                         for name in value.columns if str(value[name].dtype) == 'geometry'},
            'index': [type(value.index).__name__, str(value.index.dtype), value.index.name,
                      value.index.tolist()],
        }
    return {'left': frame(left), 'right': frame(right), 'options': options}


def key(left, right, options):
    return hashlib.sha256(json.dumps(signature(left, right, options), sort_keys=True).encode()).hexdigest()


def observations():
    manifest = json.loads((DIRECTORY / 'manifest.json').read_text())
    reference = manifest['reference']
    if tuple(reference[name] for name in ('geopandas', 'pandas', 'shapely')) != ('1.1.4', '3.0.3', '2.1.2'):
        raise ValueError('unrecognized container reference')
    return json.loads(checked(DIRECTORY, 'containers.json', manifest))


def captured_graph(families):
    manifest = json.loads((PAIRS / 'manifest.json').read_text())
    data = checked(PAIRS, f'eager-{families[0]}-{families[1]}-inner.tsv', manifest)
    graph = {tuple(map(int, row.split('\t')[:2])) for row in data.decode().splitlines()}
    if not graph:
        raise ValueError('empty captured pair graph')
    return graph


def pairs(left, right, how, positions=None):
    """Expand stored source pairs by occurrence; authored pairs and finite Point equality are exact models."""
    families = (left.attrs.get('sjoin_family'), right.attrs.get('sjoin_family'))
    if all(family in ('point', 'polygon', 'multipolygon', 'mixed') for family in families):
        graph = captured_graph(families)
        if positions is None:
            positions = tuple(frame[frame.attrs['sjoin_position']].tolist() for frame in (left, right))
    elif families == ('authored', 'authored'):
        graph = {(0, 0), (1, 1)}
        positions = tuple([frame.attrs['sjoin_labels'].index(label) for label in frame.index]
                          for frame in (left, right))
    elif families == ('xy', 'xy'):
        def xy(value):
            if value is None:
                return None
            order = '<' if value[0] == 1 else '>'
            kind, = struct.unpack_from(order + 'I', value, 1)
            if kind != 1:
                raise ValueError('finite XY Point model requires plain Point WKB')
            x, y = struct.unpack_from(order + 'dd', value, 5)
            import math
            return (x, y) if math.isfinite(x) and math.isfinite(y) else None
        a, b = ([xy(value) for value in frame.geometry.to_wkb()] for frame in (left, right))
        graph = {(i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x is not None and x == y}
        positions = (range(len(a)), range(len(b)))
    else:
        raise ValueError(f'no independent pair source: {families}')
    return expand_pairs(graph, positions, how)


def expand_pairs(graph, positions, how):
    rows = []
    for i, source in enumerate(positions[0]):
        matches = [(i, j) for j, target in enumerate(positions[1]) if (source, target) in graph]
        rows.extend(matches or ([(i, None)] if how == 'left' else []))
    return rows


def expected(left, right, how='inner', *, positions=None, **options):
    """Captured validity/layout with source gathers; unselected valid calls expose column labels only."""
    import geopandas as gpd
    import pandas as pd

    options = {'how': how, **options}
    stored = observations()
    observation = stored['descriptors'][stored['cases'][key(left, right, options)]]
    if 'error' in observation:
        raise {'ValueError': ValueError, 'TypeError': TypeError,
               'AttributeError': AttributeError}[observation['error']]()
    if not observation['unique'] or how == 'right' or options.get('predicate', 'intersects') != 'intersects':
        return pd.DataFrame(columns=observation['columns'])
    rows = pairs(left, right, how, positions)
    columns = {}
    for name, side, source in observation['sources']:
        frame = (left, right)[side]
        ranks = [row[side] for row in rows]
        if source is None:
            values = [None if i is None else frame.index[i] for i in ranks]
            column = pd.Series(values, dtype=observation['index_column_dtype'])
        else:
            column = frame[source].reset_index(drop=True).reindex(
                [-1 if i is None else i for i in ranks]).reset_index(drop=True)
        columns[name] = column.array
    labels = [left.index[i] for i, _ in rows]
    index = (pd.RangeIndex(0, name=observation['index_name'])
             if not rows and observation['index_class'] == 'RangeIndex' else
             pd.Index(labels, dtype=left.index.dtype, name=observation['index_name']))
    return gpd.GeoDataFrame(columns, geometry=left.active_geometry_name, index=index)


def captured_rows(frame):
    """The nine retained eager fixture values as an exact bag, before aggregation."""
    from collections import Counter
    import pandas as pd

    names = ('position_left', 'position_right', 'wide_left', 'wide_right', 'text_left', 'text_right',
             'geom', 'secondary_left', 'secondary_right')
    columns = [([v.lower() if isinstance(v, str) else None for v in frame[n].to_wkb(hex=True)]
                if str(frame[n].dtype) == 'geometry' else frame[n].tolist()) for n in names]
    return Counter('\t'.join(r'\N' if v is None or v is pd.NA else str(v) for v in row)
                   for row in zip(*columns))


def check():
    """Verify the finite request corpus, descriptor coverage and stored file digests offline."""
    manifest = json.loads((DIRECTORY / 'manifest.json').read_text())
    stored = observations()
    requests = json.loads(checked(DIRECTORY, 'requests.json', manifest))
    if not stored['cases'] or stored['cases'].keys() != requests['requests'].keys():
        raise ValueError('incomplete container observations')
    for digest, (a, b, options) in requests['requests'].items():
        signature = {'left': requests['inputs'][a], 'right': requests['inputs'][b], 'options': options}
        if hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest() != digest:
            raise ValueError('container input digest mismatch')
        descriptor = stored['descriptors'][stored['cases'][digest]]
        if 'error' in descriptor:
            if descriptor['error'] not in ('ValueError', 'TypeError', 'AttributeError'):
                raise ValueError('unrecognized container error')
        elif descriptor['unique'] and options['how'] in ('inner', 'left'):
            if [n for n, _, _ in descriptor['sources']] != descriptor['columns']:
                raise ValueError('incomplete container column map')
    return len(stored['cases'])


def peer_order(frame, occurrences):
    """Canonical full-row order within each stored left occurrence, including exact WKB and index labels."""
    if len(frame) != len(occurrences):
        raise AssertionError('join occurrence extent differs')
    columns = [frame[name].to_wkb().tolist() if str(frame[name].dtype) == 'geometry' else frame[name].tolist()
               for name in frame.columns]
    rows = list(zip(frame.index.tolist(), *columns))
    return sorted(range(len(rows)), key=lambda i: (occurrences[i], repr(rows[i])))


def arrow_expected(tables, indices, families, positions, how):
    """Stored container layout and pair graph, gathered from exact copied Arrow inputs."""
    import pandas as pd
    import pyarrow as pa

    descriptions = []
    for side, (table, index) in enumerate(zip(tables, indices)):
        if table['position'].to_pylist() != list(positions[side]):
            raise ValueError('source occurrence map differs from the copied inputs')
        descriptions.append({
            'columns': [(field.name, 'geometry' if field.name in ('geom', 'secondary') else
                         str(pd.ArrowDtype(field.type))) for field in table.schema],
            'active': 'geom',
            'geometry': {name: {'wkb': [None if value is None else value.hex().upper()
                                       for value in table[name].to_pylist()], 'crs': None}
                         for name in ('geom', 'secondary')},
            'index': [type(index).__name__, str(index.dtype), index.name, index.tolist()],
        })
    request = {'left': descriptions[0], 'right': descriptions[1], 'options': {'how': how}}
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    stored = observations()
    descriptor = stored['descriptors'][stored['cases'][digest]]
    if 'error' in descriptor or not descriptor['unique']:
        raise ValueError('crossing requires a captured successful unique-column join')
    graph = captured_graph(families)
    rows = expand_pairs(graph, positions, how)
    columns = {}
    for name, side, source in descriptor['sources']:
        ranks = [row[side] for row in rows]
        if source is None:
            columns[name] = pa.array(pd.Series([None if i is None else indices[side][i] for i in ranks],
                                               dtype=descriptor['index_column_dtype']))
        else:
            columns[name] = tables[side][source].take(pa.array(ranks, type=pa.int64()))
    index = pd.Index([indices[0][i] for i, _ in rows], dtype=indices[0].dtype,
                     name=descriptor['index_name'])
    return pa.table(columns), index, rows
