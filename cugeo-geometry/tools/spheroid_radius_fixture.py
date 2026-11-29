#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze/check independently authored radius inputs, expectations and Point certificates.

The fixed-point interval model owns the stored answers. Native observations are
captures only, bound to their preserved native capture manifest. check renders
C++ tables offline without running an oracle or CUDA.
"""
from pathlib import Path
import argparse
from fractions import Fraction
import json
import math
import re
import runpy
import struct

import manifest_cases
import oracle_manifest
from spheroid_arc_fixture import ewkb

DIRECTORY = Path(__file__).resolve().parents[1] / 'backends/cuda/tests/geometry/fixtures/spheroid-radius'
LICENSE = ('// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n'
           '// SPDX-License-Identifier: Apache-2.0\n\n')


def data():
    return json.loads((DIRECTORY / 'expectations.json').read_text())


def adjacent(name):
    case = json.loads((DIRECTORY / f'{name}.json').read_text())
    lower, upper = (Fraction(value, case['minimum_scale']) for value in case['minimum'])
    below, above = case['radii_m']
    if not (math.nextafter(below, math.inf) == above and
            Fraction(below) < lower <= upper < Fraction(above) and case['truth'] == [False, True]):
        raise ValueError(f'{name} adjacent radii do not bracket the enclosed minimum')
    return case


def adjacent_cases():
    witness = adjacent('oblique')
    arcs = witness['arcs']
    yield ('oblique', ['LINESTRING(' + ','.join(f'{lon} {lat}' for lon, lat in arc) + ')' for arc in arcs],
           [ewkb([*arc[0], *arc[1]]) for arc in arcs], witness['radii_m'])
    witness = adjacent('polar')
    point, line = witness['point'], witness['line']
    first, last = line
    yield ('polar', [f'POINT({point[0]} {point[1]})',
                     f'LINESTRING({first[0]} {first[1]},{last[0]} {last[1]})'],
           [ewkb([*point, *point]), ewkb([*first, *last])], witness['radii_m'])


def manifest_sets():
    witnesses = [name for name, *_ in adjacent_cases()]
    adjacent_names = [f'{name}-{side}' for name in witnesses for side in ('below', 'above')]
    return {DIRECTORY: {'cases': [r['name'] for r in data()['cases']] + adjacent_names,
                        'adjacent_witnesses': witnesses}}


def native_observation():
    provenance = json.loads((DIRECTORY / 'native-capture-manifest.json').read_bytes())
    oracle_manifest.check_identity(provenance['reference'])
    if provenance['reference']['kind'] != 'native':
        raise ValueError('native capture provenance has no native reference')
    for name in ('native-observation.json', 'capture.sql'):
        if oracle_manifest.digest((DIRECTORY / name).read_bytes()) != provenance['sha256'][name]:
            raise ValueError(f'{name}: differs from preserved native capture')
    observed = json.loads((DIRECTORY / 'native-observation.json').read_bytes())
    reference = provenance['reference']
    identity = {'server': 'server_version', 'postgis': 'postgis', 'geos': 'geos', 'proj': 'proj'}
    for observed_key, reference_key in identity.items():
        value = observed[observed_key]
        if observed_key == 'postgis':
            value = value.removeprefix('POSTGIS="').removesuffix('"')
        if value != reference[reference_key]:
            raise ValueError('native observation identity differs from preserved capture')
    return observed


def rendered():
    recorded = data()
    model = runpy.run_path(str(DIRECTORY / 'oracle.py'))
    inputs = json.loads(json.dumps(model['inputs']()))
    if json.loads((DIRECTORY / 'inputs.json').read_text()) != inputs:
        raise ValueError('authored inputs differ from model')
    shapes = {s['name']: s for s in recorded['shapes']}
    if [{k: v for k, v in s.items() if k != 'numerical'} for s in shapes.values()] != json.loads(json.dumps(inputs)):
        raise ValueError('expected shape inputs differ')
    observation = native_observation()
    shape = inputs[0]
    point = struct.pack('<BIIdd', 1, 0x20000001, 4326, *shape['atoms'][0][0])
    lines = b''.join(struct.pack('<BII4d', 1, 2, 2, *atom[2], *atom[3]) for atom in shape['atoms'])
    multi = struct.pack('<BIII', 1, 0x20000005, 4326, len(shape['atoms'])) + lines
    if (observation['point_ewkb'] != point.hex() or observation['shape_ewkb'] != multi.hex()
            or observation['radius'] != 15950 or observation['within'] is not True):
        raise ValueError('native observation differs from exact authored inputs')
    header = LICENSE + 'constexpr RadiusRow radius_rows[] = {\n'
    states = {'outside': 'outside', 'within': 'within', 'refine': 'refine'}
    for row in recorded['cases']:
        shape = shapes[row['shape']]
        atoms = []
        for atom in shape['atoms']:
            atoms.append('{' + ','.join('{' + ','.join(float(x).hex() for x in ll) + '}' for ll in atom) + '}')
        if len(atoms) == 1:
            atoms.append(atoms[0])
        header += ('  {"' + row['name'] + '",{' + ','.join(atoms) + '},' + str(len(shape['atoms'])) + ','
                   + float(row['radius']).hex() + ',' + str(row['truth']).lower() + ',ell::Within::'
                   + states[row['fine']] + ',' + str(row['require_refine']).lower() + ',State::' + row['topology'] + '},\n')
    header += '};\n'
    certs = json.loads((DIRECTORY / 'certified_points.json').read_text())
    feasible = next(row['upper'] for row in certs if row['latitudes'] == inputs[0]['latitudes'])
    if not feasible <= observation['radius'] < observation['distance']:
        raise ValueError('native Distance defect is not established by the feasible certificate')
    header += 'struct MeridianCertificate { double a,b,lower,upper; };\n'
    header += '__device__ constexpr MeridianCertificate meridian_certificates[] = {\n'
    for row in certs:
        header += '  {' + ','.join(float(v).hex() for v in [*row['latitudes'],row['lower'],row['upper']]) + '},\n'
    header += '};\n'
    outputs = {'cases.hpp': header.encode(), 'capture.sql': capture_sql().encode(),
               'capture-cases.sql': capture_cases_sql().encode()}
    for name, wkt, wkb, radii in adjacent_cases():
        definitions = (LICENSE + '#pragma once\n\n'
                       f'constexpr const char* {name}_wkt[] = {{' + ','.join(map(json.dumps, wkt)) + '};\n'
                       f'constexpr const char* {name}_wkb[] = {{' + ','.join(map(json.dumps, wkb)) + '};\n'
                       f'constexpr double {name}_radii[] = {{' + ','.join(value.hex() for value in radii) + '};\n')
        outputs[f'{name}.hpp'] = definitions.encode()
    return outputs


def capture_sql():
    shape = data()['shapes'][0]
    point = shape['atoms'][0][0]
    p = f"SRID=4326;POINT({point[0]} {point[1]})"
    lines = ','.join('(' + ','.join(f'{ll[0]} {ll[1]}' for ll in atom[2:]) + ')' for atom in shape['atoms'])
    g = f'SRID=4326;MULTILINESTRING({lines})'
    return ("-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
            "-- SPDX-License-Identifier: Apache-2.0\n\n"
            f"WITH x AS (SELECT '{p}'::geography p,'{g}'::geography g)\n"
            "SELECT json_build_object('server',current_setting('server_version'),\n"
            " 'postgis',split_part(postgis_full_version(),' [EXTENSION]',1),'geos',postgis_geos_version(),\n"
            " 'proj',split_part(postgis_proj_version(),' ',1),\n"
            " 'point_ewkb',encode(ST_AsEWKB(p::geometry),'hex'),'shape_ewkb',encode(ST_AsEWKB(g::geometry),'hex'),\n"
            " 'radius',15950,'distance',ST_Distance(p,g),'within',ST_DWithin(p,g,15950)) FROM x;\n")


def members(segments):
    values = list(dict.fromkeys(ewkb([*first, *second]) for first, second in segments))
    if len(values) == 1:
        return values[0]
    atoms = [bytes.fromhex(value) for value in values]
    typed = [(int.from_bytes(atom[1:5], 'little') & 0x1fffffff, atom[9:]) for atom in atoms]
    kinds = {kind for kind, _ in typed}
    family = next(iter(kinds)) + 3 if len(kinds) == 1 else 7
    header = struct.pack('<BIII', 1, 0x20000000 | family, 4326, len(atoms))
    children = (struct.pack('<BI', 1, kind) + payload for kind, payload in typed)
    return (header + b''.join(children)).hex()


def native_inputs():
    fixture = data()
    shapes = {row['name']: row['atoms'] for row in fixture['shapes']}
    for row in fixture['cases']:
        atoms = shapes[row['shape']]
        yield row['name'], members(a[:2] for a in atoms), members(a[2:] for a in atoms), row['radius']
    for name, _, (a, b), radii in adjacent_cases():
        for side, radius in zip(('below', 'above'), radii, strict=True):
            yield f'{name}-{side}', a, b, radius
            yield f'{name}-{side}-reverse', b, a, radius


def capture_cases_sql():
    values = [f"({i},'{name}','{a}','{b}','{radius}'::double precision)"
              for i, (name, a, b, radius) in enumerate(native_inputs())]
    return """
CREATE FUNCTION pg_temp.measure(a geography, b geography, r double precision)
RETURNS jsonb LANGUAGE plpgsql AS $observe$
DECLARE within_value boolean; within_state text; distance_value double precision; distance_state text;
BEGIN
  BEGIN within_value := ST_DWithin(a,b,r,true); EXCEPTION WHEN OTHERS THEN within_state := SQLSTATE; END;
  BEGIN distance_value := ST_Distance(a,b,true); EXCEPTION WHEN OTHERS THEN distance_state := SQLSTATE; END;
  RETURN jsonb_build_array(within_value,within_state,distance_value,distance_state);
END;
$observe$;
WITH authored(ordinal,id,a,b,r) AS (VALUES
""" + ",\n".join(values) + """)
SELECT jsonb_build_array(id,encode(x::bytea,'hex'),encode(y::bytea,'hex'),
                         encode(float8send(r),'hex'),pg_temp.measure(x,y,r))
FROM authored, LATERAL (SELECT ST_GeogFromWKB(decode(a,'hex')) x, ST_GeogFromWKB(decode(b,'hex')) y) z
ORDER BY ordinal;
"""


def verify_native(raw):
    rows = [json.loads(line) for line in raw.splitlines()]
    authored = list(native_inputs())
    if not rows or len(rows) != len(authored):
        raise ValueError('native radius capture has a different number of rows')
    for (name, a, b, radius), observed in zip(authored, rows, strict=True):
        if observed[:4] != [name, a, b, struct.pack('>d', radius).hex()]:
            raise ValueError(f'{name}: native geometry or radius changed')
        within, within_state, distance, distance_state = observed[4]
        for value, state, types in ((within, within_state, {bool}), (distance, distance_state, {int, float})):
            if not (state is None and type(value) in types or
                    isinstance(state, str) and re.fullmatch('[0-9A-Z]{5}', state) and value is None):
                raise ValueError(f'{name}: invalid native outcome')


def fields():
    return {'generator': 'tools/spheroid_radius_fixture.py',
            **manifest_sets()[DIRECTORY],
            'contract': 'fixed-point meridian certificates and interval Taylor quadrature for adjacent radii',
            'independent_model': model(),
            'native': 'observations only; mathematical metric defines expectations'}


def model():
    return {'name': 'Independent WGS84 meridian, oblique and polar minimum enclosures',
            'arithmetic': '192-fractional-bit meridian model and interval Taylor quadrature',
            'artifacts': {name: oracle_manifest.digest((DIRECTORY / name).read_bytes())
                          for name in ('oracle.py', 'oblique_oracle.py', 'polar_oracle.py', 'environment.json')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze', 'check', 'render-native'])
    parser.add_argument('--native-capture', type=Path)
    parser.add_argument('--identity', type=Path)
    args = parser.parse_args()
    capture = capture_cases_sql()
    if args.command == 'render-native':
        print(capture, end='')
        return
    if args.command == 'freeze':
        if args.native_capture is None or args.identity is None:
            parser.error('freeze requires an external native capture and build identity')
        identity = json.loads(args.identity.read_bytes())
        reference = identity['reference']
        oracle_manifest.check_identity(reference)
        if reference.get('kind') != 'native':
            raise ValueError('expected a native build identity')
        raw = args.native_capture.read_bytes()
        verify_native(raw)
        for name, value in rendered().items():
            (DIRECTORY / name).write_bytes(value)
        (DIRECTORY / 'native-cases.jsonl').write_bytes(raw)
        (DIRECTORY / 'manifest.json').write_bytes(oracle_manifest.seal(
            DIRECTORY, {**fields(), 'reference': reference}, capture=capture))
    print(f'PASS {check()} independent spheroid radius cases')


def check():
    stored = json.loads((DIRECTORY / 'manifest.json').read_text())
    problems = manifest_cases.problems(stored, manifest_sets()[DIRECTORY])
    if problems or not isinstance(stored.get('reference'), dict) or stored['reference'].get('kind') != 'native':
        raise ValueError(f'native reference or cases differ: {problems}')
    verify_native((DIRECTORY / 'native-cases.jsonl').read_bytes())
    oracle_manifest.check(DIRECTORY, stored, rendered=rendered(), fields=fields(), capture=capture_cases_sql())
    return len(manifest_sets()[DIRECTORY]['cases'])


if __name__ == '__main__':
    main()
