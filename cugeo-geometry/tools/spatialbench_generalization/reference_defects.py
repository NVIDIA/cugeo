#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate and check reference-defect sidecars; recompute the zone DWithin count model.

`generate --case DIR --scale S --raw FILE --data ROOT --record FILE --radius R`
reads a run.py reference cache entry, verifies its pinned engine/SQL/input identity,
and writes RECORD and adjacent .expected.json and .raw.json artifacts. SQL must be
`model_sql(radius)`. No discrepancy means failure, including an upstream repair.
`check --record FILE --case DIR` checks stored artifacts offline, without engines
or external data. It checks every stored row, identity and affected key, but does
not recompute the model. The runner additionally hashes the actual input files
and recomputes the model in the pinned reference environment before grading.
`check` without --record checks every corpus sidecar and the generated analytic
controls. `generate-controls` writes model-controls.json from rational rectangles;
`check-controls` checks that artifact without importing Shapely or PyArrow.
`model --record FILE --data ROOT --out FILE` recomputes from Parquet inputs.

Paths in records are relative to the repository root, except input paths, which
are relative to the dataset root. Only planar XY valid Polygon/MultiPolygon or
NULL/EMPTY boundaries, unique int64 zone keys and non-null subtype strings are
accepted. NULL/EMPTY boundaries make no pairs. Counts are exact integers; the geometry oracle
double-precision distance <= radius defines membership, not an exact-arithmetic
proof. STRtree prunes candidates and the geometry oracle tests the distance threshold.
Exit 1 means missing, stale or invalid evidence; no model failure falls back.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FORMAT = 'spatialbench-reference-defect'
COLUMNS = ['z_zonekey', 'zone_count']
DATA_SOURCE = {'repository': 'https://huggingface.co/datasets/apache-sedona/spatialbench',
               'revision': 'b623fb7d7d9d9f5a0f35dd1f25197b51b7864c6b', 'dataset': 'v0.1.0'}


class Invalid(ValueError):
    """Invalid evidence, classified by `code` rather than message text."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f'{code}: {detail}')


def require(condition, code: str, detail: str) -> None:
    if not condition:
        raise Invalid(code, detail)


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sql_digest(sql: str) -> str:
    return hashlib.sha256(sql.encode()).hexdigest()


def relative(root: Path, name: str) -> Path:
    require(isinstance(name, str) and bool(name), 'identity', 'missing relative path')
    path = root / name
    require(not Path(name).is_absolute() and path.resolve().is_relative_to(root.resolve()),
            'identity', f'path outside root: {name}')
    return path


def read(path: Path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise Invalid('artifact', f'{path}: {error}') from error


def model_sql(radius: float) -> str:
    require(type(radius) in (float, int) and math.isfinite(radius) and radius >= 0,
            'model', 'radius must be finite and nonnegative')
    return ("SELECT c.z_zonekey, COUNT(*) AS zone_count FROM zone c JOIN zone z ON "
            "ST_DWithin(ST_GeomFromWKB(c.z_boundary),ST_GeomFromWKB(z.z_boundary),"
            f"{radius}) WHERE c.z_subtype='county' GROUP BY c.z_zonekey ORDER BY c.z_zonekey")


def table(value: dict) -> dict[int, list]:
    require(isinstance(value, dict) and value.get('columns') == COLUMNS and
            isinstance(value.get('rows'), list) and bool(value['rows']), 'rows', 'missing complete typed table')
    keyed = {}
    for row in value['rows']:
        require(isinstance(row, list) and len(row) == 2 and
                all(isinstance(cell, list) and len(cell) == 2 and cell[0] == 'int' and
                    type(cell[1]) is int for cell in row) and row[1][1] > 0,
                'rows', 'expected int key and positive int count')
        key = row[0][1]
        require(key not in keyed, 'keys', f'duplicate result key {key}')
        keyed[key] = row
    require(list(keyed) == sorted(keyed), 'rows', 'result keys must be ordered')
    return keyed


def differences(expected: dict, observed: dict) -> list[dict]:
    correct, actual = table(expected), table(observed)
    require(correct.keys() == actual.keys(), 'keys', 'missing or additional result keys')
    return [{'key': key, 'observed': actual[key], 'expected': correct[key]}
            for key in correct if actual[key] != correct[key]]


def checked_artifact(item: dict, root: Path) -> tuple[Path, dict]:
    require(isinstance(item, dict) and set(item) == {'path', 'sha256'}, 'artifact', 'missing artifact identity')
    path = relative(root, item['path'])
    try:
        require(digest(path) == item['sha256'], 'artifact', f'stale artifact {path}')
    except OSError as error:
        raise Invalid('artifact', str(error)) from error
    return path, read(path)


def context(r: dict, case: dict, scale: str, versions: dict, worker: str) -> None:
    """Validate SQL, model, engine and source identities independently of stored result artifacts."""
    require(isinstance(r, dict) and r.get('format') == FORMAT, 'identity', 'unknown record format')
    require(r.get('scale') == scale and scale in ('sf0.1', 'sf1', 'sf10'), 'identity', 'scale mismatch')
    engine = r.get('engine')
    require(isinstance(engine, str) and engine in versions and r.get('versions') == versions[engine],
            'identity', 'engine version mismatch')
    require(r.get('sql_sha256') == sql_digest(case['sql']) and
            r.get('ref_sql_sha256') == sql_digest(case['ref_sql']), 'identity', 'SQL changed')
    require(r.get('source') == DATA_SOURCE, 'identity', 'source provenance changed')
    require(r.get('reference_worker_sha256') == worker, 'identity', 'reference worker changed')
    model = r.get('model')
    require(isinstance(model, dict), 'identity', 'missing model identity')
    require(model == {'name': 'zone-dwithin-counts', 'radius': model.get('radius'),
                      'sha256': digest(Path(__file__))}, 'identity', 'model identity changed')
    sql = model_sql(r['model']['radius'])
    require(case['sql'].strip().rstrip(';') == sql and case['ref_sql'].strip().rstrip(';') == sql and
            case['tables'] == {'zone': 'zone'}, 'model', 'SQL does not describe the model')
    mv = r.get('model_versions')
    require(isinstance(mv, dict) and set(mv) == {'shapely', 'geos'} and
            all(isinstance(v, str) and v for v in mv.values()), 'identity', 'missing model versions')
    inputs = r.get('inputs')
    require(isinstance(inputs, list) and bool(inputs), 'identity', 'missing inputs')
    names = []
    for item in inputs:
        require(isinstance(item, dict) and set(item) == {'path', 'sha256'} and
                isinstance(item.get('sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', item['sha256']) is not None,
                'identity', 'invalid input identity')
        name = item['path']
        require(isinstance(name, str) and re.fullmatch(rf'{re.escape(scale)}/zone/[^/]+\.parquet', name),
                'identity', 'unexpected source shard')
        names.append(name)
    require(len(names) == len(set(names)) and names == sorted(names), 'identity', 'duplicate/unordered inputs')


def raw_identity(raw: dict, r: dict, case: dict, scale: str, versions: dict) -> None:
    """Validate the captured engine answer's provenance before writing or selecting artifacts."""
    engine = r['engine']
    require(isinstance(raw, dict) and raw.get('engine') == engine, 'identity', 'raw engine mismatch')
    identity = raw.get('reference', {})
    require(isinstance(identity, dict) and identity.get('sql') == case['ref_sql'] and
            identity.get('dataset') == f'v0.1.0/{scale}' and
            identity.get('versions') == {engine: versions[engine]} and
            isinstance(identity.get('engines'), str) and engine in identity['engines'].split(',') and
            identity.get('worker') == r.get('reference_worker_sha256') and
            isinstance(identity.get('worker'), str) and re.fullmatch('[0-9a-f]{64}', identity['worker']),
            'identity', 'raw provenance mismatch')


def load(record: Path, case: dict, scale: str, versions: dict, worker: str, root: Path = ROOT) -> tuple[dict, dict, dict]:
    """Validate stored evidence offline. Return record, expected table and original raw cache entry."""
    r = read(record)
    context(r, case, scale, versions, worker)
    _, expected = checked_artifact(r.get('expected'), root)
    _, raw = checked_artifact(r.get('raw'), root)
    raw_identity(raw, r, case, scale, versions)
    delta = differences(expected, raw)
    require(bool(delta), 'discrepancies', 'reference has no defect')
    require(r.get('affected') == delta, 'discrepancies', 'affected keys/values differ from raw discrepancies')
    return r, expected, raw


def input_identity(record: dict, data: Path) -> list[dict]:
    paths = sorted((data / record['scale'] / 'zone').glob('*.parquet'))
    require([p.relative_to(data).as_posix() for p in paths] == [i['path'] for i in record['inputs']],
            'identity', 'source shard set changed')
    result = [{'path': p.relative_to(data).as_posix(), 'sha256': digest(p)} for p in paths]
    require(result == record['inputs'], 'identity', 'source bytes changed')
    return result


def compute(record: dict, data: Path) -> dict:
    """Complete typed counts and pair keys from original Parquet WKB, independently of either SQL engine."""
    import pyarrow.parquet as pq
    import shapely

    input_identity(record, data)
    files = [relative(data, i['path']) for i in record['inputs']]
    source = pq.read_table(files, columns=['z_zonekey', 'z_subtype', 'z_boundary'], use_threads=False)
    keys, subtypes = source['z_zonekey'].to_pylist(), source['z_subtype'].to_pylist()
    require(all(type(k) is int and -(1 << 63) <= k < (1 << 63) for k in keys) and len(keys) == len(set(keys)) and
            all(isinstance(s, str) for s in subtypes), 'model', 'invalid zone keys/subtypes')
    geometries = shapely.from_wkb(source['z_boundary'].to_pylist())
    del source
    require(all(g is None or (not shapely.has_z(g) and not shapely.has_m(g) and
                              (g.is_empty or (g.geom_type in ('Polygon', 'MultiPolygon') and g.is_valid)))
                for g in geometries), 'model', 'requires valid planar polygon boundaries')
    tree = shapely.STRtree(geometries)
    radius = record['model']['radius']
    rows, pairs = [], []
    for i, subtype in enumerate(subtypes):
        if subtype != 'county' or geometries[i] is None or geometries[i].is_empty:
            continue
        near = tree.query(geometries[i], predicate='dwithin', distance=radius)
        matches = sorted(keys[j] for j in near)
        if matches:
            rows.append([['int', keys[i]], ['int', len(matches)]])
            pairs.append([keys[i], matches])
    rows.sort(key=lambda row: row[0][1])
    pairs.sort(key=lambda pair: pair[0])
    answer = {'columns': COLUMNS, 'rows': rows}
    table(answer)
    return {'table': answer, 'pairs': pairs,
            'versions': {'shapely': shapely.__version__, 'geos': shapely.geos_version_string}}


def resolve(r: dict, expected: dict, observed: dict, recomputed: dict) -> dict:
    """Select independently recomputed rows only for the defective answering engine; retain raw fields."""
    if observed['engine'] != r['engine']:
        return observed
    require(isinstance(recomputed, dict), 'model', 'missing recomputed result')
    require(recomputed.get('versions') == r['model_versions'], 'identity', 'model engine versions changed')
    require(recomputed.get('table') == expected, 'model', 'recomputed model disagrees with expected rows')
    require(differences(expected, observed) == r['affected'], 'discrepancies', 'reference changed or repaired')
    return observed | expected | {'raw_reference': observed, 'engine': 'independent:zone-dwithin-counts'}


def artifact(path: Path, root: Path) -> dict:
    return {'path': path.resolve().relative_to(root.resolve()).as_posix(), 'sha256': digest(path)}


def generate(case: dict, scale: str, raw: dict, data: Path, record: Path, radius: float,
             versions: dict, worker: str, root: Path = ROOT) -> dict:
    """Write artifacts from the independently executed model and a pinned runner cache entry."""
    require(raw.get('engine') in versions, 'identity', 'unknown answering engine')
    engine = raw['engine']
    r = {'format': FORMAT, 'scale': scale, 'engine': engine, 'versions': versions[engine],
         'sql_sha256': sql_digest(case['sql']), 'ref_sql_sha256': sql_digest(case['ref_sql']),
         'source': DATA_SOURCE, 'reference_worker_sha256': worker,
         'model': {'name': 'zone-dwithin-counts', 'radius': radius, 'sha256': digest(Path(__file__))},
         'inputs': [{'path': p.relative_to(data).as_posix(), 'sha256': digest(p)}
                    for p in sorted((data / scale / 'zone').glob('*.parquet'))]}
    computed = compute(r, data)
    delta = differences(computed['table'], raw)
    require(bool(delta), 'discrepancies', 'reference has no defect; no record generated')
    r.update(model_versions=computed['versions'], affected=delta)
    context(r, case, scale, versions, worker)
    raw_identity(raw, r, case, scale, versions)
    record.parent.mkdir(parents=True, exist_ok=True)
    for key, value in [('expected', computed['table']), ('raw', raw)]:
        path = record.with_suffix(f'.{key}.json')
        path.write_text(json.dumps(value, indent=1) + '\n')
        r[key] = artifact(path, root)
    record.write_text(json.dumps(r, indent=1) + '\n')
    load(record, case, scale, versions, worker, root)
    return r


def controls() -> dict:
    """Analytic rectangles, including NULL/EMPTY, duplicates and a distance-equals-radius boundary."""
    inputs = [(1, 'county', (0, 0, 1, 1)), (2, 'county', (2, 0, 3, 1)),
              (3, 'region', (0, 0, 1, 1)), (4, 'county', (10, 0, 11, 1)),
              (5, 'county', None), (6, 'county', ())]
    source, expected = [], []
    for key, subtype, box in inputs:
        if box is None:
            wkb = None
        elif not box:
            wkb = struct.pack('<BII', 1, 3, 0).hex()
        else:
            x0, y0, x1, y1 = box
            coords = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            wkb = (struct.pack('<BIII', 1, 3, 1, 5) +
                   b''.join(struct.pack('<dd', *xy) for xy in coords)).hex()
        source.append({'key': key, 'subtype': subtype, 'wkb': wkb})
        if subtype == 'county' and box:
            count = 0
            for _, _, other in inputs:
                if other:
                    dx = Fraction(max(box[0] - other[2], other[0] - box[2], 0))
                    dy = Fraction(max(box[1] - other[3], other[1] - box[3], 0))
                    count += dx * dx + dy * dy <= 1
            expected.append([['int', key], ['int', count]])
    return {'radius': 1.0, 'inputs': source, 'expected': {'columns': COLUMNS, 'rows': expected}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['generate', 'check', 'model', 'generate-controls', 'check-controls'])
    parser.add_argument('--record', type=Path)
    parser.add_argument('--controls', type=Path, default=Path(__file__).with_name('model-controls.json'))
    parser.add_argument('--case', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--scale', choices=['sf0.1', 'sf1', 'sf10'])
    parser.add_argument('--radius', type=float, default=0.001)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--held', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.command in ('generate-controls', 'check-controls'):
            rendered = json.dumps(controls(), indent=1) + '\n'
            if args.command == 'generate-controls':
                args.controls.write_text(rendered)
            else:
                require(args.controls.read_text() == rendered, 'artifact', 'analytic controls changed')
            print(f'{args.command}: verified {args.controls}')
            return
        if args.command == 'check' and args.record is None:
            require(args.controls.read_text() == json.dumps(controls(), indent=1) + '\n',
                    'artifact', 'analytic controls changed')
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from spatialbench_generalization import run
            count = 0
            for case in run.load_cases(None):
                if case.get('reference_defect'):
                    record = relative(ROOT, case['reference_defect'])
                    r = read(record)
                    load(record, case, r['scale'], run.declared_versions(run.SEDONA_ENV), sql_digest(run.REF_WORKER))
                    count += 1
            print(f'check: verified analytic controls and {count} corpus defect records')
            return
        require(args.record is not None, 'usage', 'needs --record')
        if args.command == 'model':
            require(args.data is not None and args.out is not None, 'usage', 'model needs --data and --out')
            args.out.write_text(json.dumps(compute(read(args.record), args.data)))
        else:
            require(args.case is not None, 'usage', 'needs --case')
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from spatialbench_generalization import run
            cases = [c for c in run.load_cases(None) if c['dir'].resolve() == args.case.resolve()]
            require(len(cases) == 1, 'usage', '--case must name a corpus case directory')
            case = cases[0]
            if args.command == 'generate' and not args.held:
                require(args.timeout > 0, 'usage', '--timeout must be positive')
                with tempfile.TemporaryDirectory(prefix='spatialbench-generate-') as tmp:
                    marker = Path(tmp) / 'scope'
                    cmd = run.scoped(args.timeout, [sys.executable, str(Path(__file__)), *sys.argv[1:], '--held'], marker)
                    done = subprocess.run(cmd)
                    if not marker.exists():
                        raise run.scope_failure('reference-defect generation', f'exit {done.returncode}')
                    raise SystemExit(done.returncode)
            versions = run.declared_versions(run.SEDONA_ENV)
            if args.command == 'generate':
                require(args.raw is not None and args.data is not None and args.scale is not None,
                        'usage', 'generate needs --raw, --data and --scale')
                import importlib.metadata
                import tomllib
                lock = tomllib.loads((run.SEDONA_ENV / 'uv.lock').read_text())
                shapely_pin = next(p['version'] for p in lock['package'] if p['name'] == 'shapely')
                require(importlib.metadata.version('shapely') == shapely_pin,
                        'identity', 'generate must use the pinned reference Shapely environment')
                generate(case, args.scale, read(args.raw), args.data, args.record, args.radius,
                         versions, sql_digest(run.REF_WORKER))
            else:
                r = read(args.record)
                load(args.record, case, r['scale'], versions, sql_digest(run.REF_WORKER))
            print(f'{args.command}: verified {args.record}')
    except (Invalid, OSError, KeyError, TypeError) as error:
        sys.exit(f'reference defect: {error}')


if __name__ == '__main__':
    main()
