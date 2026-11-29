# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sealed scalar-distance argument observations; geometry answers remain PostGIS-owned."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'tests/fixtures/eager-distance-arguments.json'


def operand(spec):
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    kind, value = spec['kind'], spec['value']
    dtype = spec.get('dtype')
    if isinstance(dtype, dict):
        dtype = pd.SparseDtype(dtype['subtype'], dtype['fill'])
    if kind == 'ndarray':
        return np.array(value, dtype=dtype)
    if kind == 'pandas_array':
        return pd.array(value, dtype=dtype)
    if kind == 'index':
        return pd.Index(value, dtype=dtype)
    if kind == 'series':
        return pd.Series(value, index=spec.get('index'), dtype=dtype)
    if kind == 'arrow':
        return pa.array(value)
    if kind == 'chunked':
        return pa.chunked_array(value)
    if kind == 'range':
        return range(value)
    if kind == 'tuple':
        return tuple(value)
    if kind == 'numpy':
        return getattr(np, spec['dtype'])(value)
    if kind == 'integer':
        return 10 ** value
    if kind == 'float':
        return float(value)
    if kind != 'literal':
        raise ValueError(f'unknown distance argument kind: {kind}')
    return value


def load(path=PATH):
    import sys
    sys.path.insert(0, str(ROOT / 'tools'))
    import oracle_manifest

    def identity(value):
        if (oracle_manifest._identity(value) or
                tuple(value.get(k) for k in ('geopandas', 'pandas', 'shapely', 'geos')) !=
                ('1.1.4', '3.0.3', '2.1.2', '3.13.1')):
            raise ValueError('distance argument reference drift')

    record = json.loads(path.read_bytes())
    oracle_manifest.check(path.parent, record, names=(), unrecorded=None, identity=identity)
    names = list(record['inputs'])
    expected = [(name, n, crs, other) for name in names for n in (3, 0)
                for crs in (None, 4326) for other in ('point', 'invalid')]
    if not names or [(r['input'], r['n'], r['crs'], r['other']) for r in record['cases']] != expected:
        raise ValueError('incomplete distance argument capture')
    expected_buffer = [(name, n, crs) for name in record['buffer_inputs']
                       for n in (3, 0) for crs in (None, 4326)]
    if not expected_buffer or [(r['input'], r['n'], r['crs']) for r in record['buffer_cases']] != expected_buffer:
        raise ValueError('incomplete Buffer argument capture')
    return record
