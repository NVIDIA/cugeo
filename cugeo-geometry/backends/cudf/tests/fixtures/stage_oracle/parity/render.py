# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render native cases from externally captured data; never runs a reference.

Checks provenance and captured files through `oracle_manifest.check` before
rendering. `--check` also verifies the stored header and renderer digests.
Without it, regenerates the header and reseals those digests and the
shared native input after matching its captured declarations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

NATIVE_INPUT = 'backends/cudf/tests/fixtures/stage_oracle/stage_oracle.inc'
CAPTURE_ENVIRONMENT = 'tests/fixtures/transform-accuracy/capture-environment.json'
NONFINITE_HULL = 'nonfinite_hull'
NONFINITE_HULL_SEALED = ('responses.json', 'request/table.json', 'raw/environment.txt', 'raw/container-inspect.json')
SETTINGS = 'server_version|data_directory|listen_addresses|server_encoding|extra_float_digits|bytea_output'
CAPTURED_FILES = ('spatial_error_parity.json', 'additional.json', 'mapped/rows.jsonl',
                  'mapped/inputs.json', 'mapped/capture-receipt.json', f'{NONFINITE_HULL}/SHA256SUMS',
                  *(f'{NONFINITE_HULL}/{name}' for name in NONFINITE_HULL_SEALED))
RESEALED_FILES = ('oracle.inc', 'render.py')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from generate import cpp_string  # noqa: E402
import oracle_manifest  # noqa: E402

SPDX_HEADER = [
    '// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.',
    '// SPDX-License-Identifier: Apache-2.0', '']


def optional_column(values, name: str, bits: int = 64) -> str:
    cells = ', '.join('{}' if value is None else '{' + str(int(value)) + '}' for value in values)
    return f'inline std::optional<std::int{bits}_t> const {name}[] = {{{cells}}};'


def check_native_inputs(tables: list[dict]) -> None:
    """Match every captured input column and row count against its native declaration."""
    lines = (oracle_manifest.ROOT / NATIVE_INPUT).read_text().splitlines()
    if not tables:
        raise ValueError('no captured native input tables')
    for table in tables:
        prefix = 'k' + ''.join(part.title() for part in table['name'].split('_'))
        declarations = [f'inline constexpr std::size_t {prefix}Rows = {len(table["rows"])};']
        for index, column in enumerate(table['columns']):
            values = [row[index] for row in table['rows']]
            name = prefix + column['name'].title()
            if column['tag'] == 'g':
                cells = ', '.join(cpp_string(value) for value in values)
                declarations.append(f'inline char const* const {name}Wkb[] = {{{cells}}};')
            elif column['tag'] in ('i', 'd'):
                declarations.append(optional_column(values, name))
            else:
                raise ValueError(f'unsupported captured native input type: {column["tag"]}')
        if any(lines.count(declaration) != 1 for declaration in declarations):
            raise ValueError(f'native input differs from captured rows: {table["name"]}')


def psql_row(lines: list[str], header: str) -> dict:
    """The row under the header line `header` of unaligned psql output."""
    return dict(zip(header.split('|'), lines[lines.index(header) + 1].split('|'), strict=True))


def check_nonfinite_hull(additional: dict, capture: dict) -> None:
    """Match the cases and appended `hp_srid` rows that `capture['nonfinite_hull']` records against
    their own external capture, which its SHA256SUMS seals.

    The seal must hold each stored capture file and identical outputs of both passes of each case.
    The captured table must equal the stored table, and its rows after the archived ones must be the
    recorded rows. Each recorded case must equal the stored case but for `status`, the cuGeo mapping
    the capture does not hold. The capture's image must be the manifest's `capture.image`; its data
    directory, initdb arguments and PostGIS version must be the recorded ones.
    """
    record = capture['nonfinite_hull']
    directory = HERE / NONFINITE_HULL
    lines = (line.split('  ', 1) for line in (directory / 'SHA256SUMS').read_text().splitlines())
    sealed = {name.removeprefix('./'): value for value, name in lines}
    for name in NONFINITE_HULL_SEALED:
        if sealed.get(name) != hashlib.sha256((directory / name).read_bytes()).hexdigest():
            raise ValueError(f'nonfinite hull capture differs from its seal: {name}')
    environment = (directory / 'raw/environment.txt').read_text().splitlines()
    container, = json.loads((directory / 'raw/container-inspect.json').read_text())
    initdb, = (value.removeprefix('POSTGRES_INITDB_ARGS=') for value in container['Config']['Env']
               if value.startswith('POSTGRES_INITDB_ARGS='))
    table = json.loads((directory / 'request/table.json').read_text())
    archived = table.pop('archived_rows')
    if container['Image'] != capture['image'].split(' ')[0] or table != additional['tables'][0]:
        raise ValueError('nonfinite hull capture does not bind the stored image and hp_srid table')
    if not record['cases'] or record != {
            'cases': record['cases'],
            'data_directory': psql_row(environment, SETTINGS)['data_directory'],
            'initdb': initdb,
            'postgis_full_version': psql_row(environment, 'postgis_full_version')['postgis_full_version'],
            'rows': [int(row[0]) for row in table['rows'][archived:]],
            'seal': f'{NONFINITE_HULL}/SHA256SUMS'}:
        raise ValueError('nonfinite hull capture differs from its manifest record')
    responses = {case['name']: case for case in json.loads((directory / 'responses.json').read_text())['cases']}
    stored = {case['name']: case for case in additional['cases']}
    for name in record['cases']:
        captured = {key: value for key, value in responses[name].items() if key != 'repeat_identical'}
        passes = [{kind: sealed[f'raw/pass{n}/{name}.{kind}'] for kind in ('out', 'err', 'rc')} for n in (1, 2)]
        if (passes[0] != passes[1]
                or {key: value for key, value in stored[name].items() if key != 'status'} != captured):
            raise ValueError(f'nonfinite hull captured outcome differs: {name}')


def render() -> bytes:
    legacy = json.loads((HERE / 'spatial_error_parity.json').read_text())
    additional = json.loads((HERE / 'additional.json').read_text())
    mapped = HERE / 'mapped'
    receipt = json.loads((mapped / 'capture-receipt.json').read_text())
    for name, digest in receipt['sha256'].items():
        if hashlib.sha256((mapped / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'mapped capture differs: {name}')
    inputs = json.loads((mapped / 'inputs.json').read_text())
    check_native_inputs(legacy['tables'])
    table = next(table for table in legacy['tables'] if table['name'] == 'pp_bldg')
    if inputs['rows'] != [{'id': None if row[0] is None else int(row[0]), 'wkb': row[1]}
                          for row in table['rows']]:
        raise ValueError('mapped capture does not bind the complete pp_bldg input')
    check_nonfinite_hull(additional, json.loads((HERE / 'manifest.json').read_text())['capture'])
    by_name = {case['name']: case for case in additional['cases']}
    for line in (mapped / 'rows.jsonl').read_text().splitlines():
        captured = json.loads(line)
        captured['rows'] = [[None if cell is None else str(cell) for cell in row]
                            for row in captured['rows']]
        case = by_name[captured['name']]
        if captured != {key: case[key] for key in captured}:
            raise ValueError(f'mapped captured outcome differs: {case["name"]}')
    cases = legacy['cases'] + additional['cases']
    if not cases or len({case['name'] for case in cases}) != len(cases):
        raise ValueError('expected nonempty distinct captured cases')
    out = [*SPDX_HEADER, '#pragma once', '', 'namespace stage_oracle {', '']
    table, = additional['tables']
    columns = {column['name']: i for i, column in enumerate(table['columns'])}
    out.append(f'inline constexpr std::size_t kHullSridRows = {len(table["rows"])};')
    for field, name in [('grp', 'kHullSridGrp'), ('pt', 'kHullSridPointWkb')]:
        values = ', '.join(cpp_string(row[columns[field]]) for row in table['rows'])
        out.append(f'inline char const* const {name}[] = {{{values}}};')
    keep = [int(row[columns['keep']]) for row in table['rows']]
    out.append(optional_column(keep, 'kHullSridKeep', 32))
    entries, messages = [], []
    for case in cases:
        name = case['name']
        rows = case['rows']
        width = len(case['types'])
        if not width or (rows is not None and any(len(row) != width for row in rows)):
            raise ValueError(f'{name}: invalid captured row width')
        cells = 'nullptr'
        if rows:
            cells = f'k_parity_{name}_cells'
            values = ', '.join(cpp_string(cell) for row in rows for cell in row)
            out.append(f'inline char const* const {cells}[] = {{{values}}};')
        status = case['status'].replace('SCUDF_', 'CUGEO_GEOMETRY_CUDF_', 1)
        if (status == 'CUGEO_GEOMETRY_CUDF_SUCCESS') != (case['sqlstate'] is None and rows is not None):
            raise ValueError(f'{name}: inconsistent captured outcome')
        if case['sqlstate'] is not None:
            if not case['message']:
                raise ValueError(f'{name}: missing captured diagnostic')
            messages.append(f'  {{{cpp_string(name)}, {cpp_string(case["message"])}}},')
        entries.append('  {' + ', '.join([
            cpp_string(name), cpp_string(case['sql']), cpp_string(status),
            str(case['ordered']).lower(), cpp_string(case['types']), str(len(rows or [])),
            cells, cpp_string(status), 'nullptr']) + '},')
    out += ['', 'inline Case const kErrorParityCases[] = {', *entries, '};', '',
            'inline ErrorMessage const kErrorParityMessages[] = {', *messages,
            '  {nullptr, nullptr},', '};', '', '}  // namespace stage_oracle', '']
    return '\n'.join(out).encode()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((HERE / 'manifest.json').read_text())
    inputs = (NATIVE_INPUT, CAPTURE_ENVIRONMENT)
    if args.check:
        oracle_manifest.check(HERE, manifest, inputs=inputs)
    else:
        recorded = manifest.get('sha256')
        oracle_manifest.check_records(recorded, 'sha256')
        if set(recorded) != set(CAPTURED_FILES + RESEALED_FILES):
            raise oracle_manifest.StoredOracleError('stored files: parity manifest names unexpected files')
        recorded_inputs = manifest.get('input_sha256')
        oracle_manifest.check_records(recorded_inputs, 'input_sha256')
        if set(recorded_inputs) != set(inputs):
            raise oracle_manifest.StoredOracleError('stored files: parity manifest names unexpected inputs')
        captured = {
            **manifest,
            'sha256': {name: recorded[name] for name in CAPTURED_FILES},
            'input_sha256': {CAPTURE_ENVIRONMENT: recorded_inputs[CAPTURE_ENVIRONMENT]},
        }
        oracle_manifest.check(HERE, captured, inputs=(CAPTURE_ENVIRONMENT,), unrecorded=RESEALED_FILES)
    header = render()
    target = HERE / 'oracle.inc'
    if args.check:
        if target.read_bytes() != header:
            raise SystemExit('stored native parity header differs; run render.py')
        print('external parity render: stored cases and input rows match')
    else:
        target.write_bytes(header)
        fields = {key: value for key, value in manifest.items()
                  if key not in oracle_manifest.DIGESTS}
        fields['input_sha256'] = oracle_manifest.input_digests(inputs)
        (HERE / 'manifest.json').write_bytes(oracle_manifest.seal(
            HERE, fields, names=CAPTURED_FILES + RESEALED_FILES))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
