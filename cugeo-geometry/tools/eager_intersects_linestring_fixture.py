#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check stored positional LineString Intersects answers offline."""
import argparse
import csv
import json
import re
from pathlib import Path

import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'tests/fixtures/eager-intersects-linestring'


def case_keys(sql):
    start = '    WITH cases(family, slot, name, line_text, other_text) AS (VALUES\n'
    end = '\n    ), operands AS ('
    if sql.count(start) != 1 or sql.count(end) != 1:
        raise ValueError('invalid capture case declaration')
    declaration = sql.split(start, 1)[1].split(end, 1)[0]
    literal = r"(?:NULL|'[^']*')"
    pattern = re.compile(r"\s*\('([^']+)', (0|[1-9][0-9]*), '([^']+)', "
                         + literal + r", " + literal + r"\)(,?)")
    lines = declaration.splitlines()
    keys = []
    for index, line in enumerate(lines):
        match = pattern.fullmatch(line)
        if match is None or bool(match[4]) != (index < len(lines) - 1):
            raise ValueError('invalid capture case')
        keys.append((match[1], int(match[2]), match[3]))
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('empty or duplicate capture cases')
    return sorted(keys, key=lambda key: (key[0], key[1]))


def checked_rows(directory):
    keys = case_keys((directory / 'capture.sql').read_text())
    with (directory / 'rows.tsv').open() as file:
        reader = csv.DictReader(file, delimiter='\t')
        if reader.fieldnames != ['family', 'slot', 'name', 'line_wkb', 'other_wkb',
                                 'forward', 'reverse', 'eager']:
            raise ValueError('invalid LineString columns')
        rows = list(reader)
    if [(r['family'], int(r['slot']), r['name']) for r in rows] != keys:
        raise ValueError('LineString cases differ from capture inputs')
    for row in rows:
        if (row['forward'] not in ('t', 'f', '\\N') or row['reverse'] != row['forward']
                or row['eager'] != ('f' if row['forward'] == '\\N' else row['forward'])):
            raise ValueError('invalid stored predicate answers')
    return rows


def load(directory=DIRECTORY):
    manifest = json.loads((directory / 'manifest.json').read_text())
    oracle_manifest.check(directory, manifest)
    return checked_rows(directory)


def regenerate(provenance, directory=DIRECTORY):
    checked_rows(directory)
    observed = json.loads((directory / 'observed.json').read_text())
    probe = json.loads(provenance.read_text())
    reference = {key: observed[key] for key in ('server_version', 'postgis', 'geos', 'proj',
                                                 'postgis_full_version')}
    reference.update({key: probe[key] for key in ('build', 'data_directory', 'initdb')})
    reference['pin_image'] = oracle_manifest.PIN['image']
    oracle_manifest.check_identity(reference)
    manifest = dict(generator='tools/eager_intersects_linestring_fixture.py', reference=reference)
    (directory / 'manifest.json').write_bytes(oracle_manifest.seal(directory, manifest))
    return load(directory)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provenance', type=Path, help='container probe for manifest regeneration')
    args = parser.parse_args()
    rows = regenerate(args.provenance) if args.provenance else load()
    print(f'checked {len(rows)} LineString pairs')
