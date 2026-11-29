#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inputs of the stored coverage, supplied-pair, point and areal-relation fixtures.

Owns: the WKB rows and pair lists the four fixtures store (`smoke_rows`,
`replay_inputs`, `point_inputs`, `relate_inputs` and the relate pair sets), their
offline checks against the stored files and manifests (`check_smoke`,
`check_replay`, `check_point`, `check_relate`), and the comparison of a built
relation-source inventory with a retained receipt (`check_relate_source`).
Does not own: the stored answers, which are manifest-sealed reference output
(`tools/oracle_manifest.py verify`), or the probe that reads them.

Every check reads files only. `--check-relate-source` is the command form of
`check_relate_source`; a missing, malformed or different input fails.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools'))
import oracle_manifest

PRODUCER = ('not in the repository: backends/spatial-cuda/benchmarks/coverage-study/run.py; '
            'removed with the live PostGIS reference')


def ring(cx, cy, radius, count=128, yscale=1, angle=0):
    points = []
    for i in range(count):
        t = 2 * math.pi * i / count
        x, y = radius * math.cos(t), radius * yscale * math.sin(t)
        points.append((cx + x * math.cos(angle) - y * math.sin(angle),
                       cy + x * math.sin(angle) + y * math.cos(angle)))
    return points + points[:1]


def polygon(*rings):
    data = struct.pack('<BII', 1, 3, len(rings))
    for points in rings:
        data += struct.pack('<I', len(points))
        data += b''.join(struct.pack('<dd', *point) for point in points)
    return data


def rows_text(rows):
    return ''.join(f'{key}\t{wkb.hex() if wkb is not None else "NULL"}\n' for key, wkb in rows)


def smoke_rows():
    rows = [polygon(ring(0, 0, 10), list(reversed(ring(0, 0, 5)))),
            polygon(ring(0, 0, 1)), polygon(ring(3, 0, .5)), polygon(ring(7, 0, .5)),
            polygon(ring(0, 0, 12)), polygon(ring(8, 0, 4)),
            polygon(ring(20, 0, 10)), polygon(ring(20, 0, 1)),
            polygon(ring(0, 0, 10, 128, .01, .7)),
            polygon(ring(0, 1, 10, 128, .01, .7)), None, polygon()]
    rows += [rows[0], struct.pack('<BII', 1, 6, 2) + polygon(ring(-30, 0, 2)) + polygon(ring(-20, 0, 2)),
             polygon(ring(-25, 0, .2))]
    return list(enumerate(rows))


def replay_inputs():
    point = lambda x, y: struct.pack('<BIdd', 1, 1, x, y)
    def line(*points):
        return struct.pack('<BII', 1, 2, len(points)) + b''.join(struct.pack('<dd', *p) for p in points)
    square = polygon([(-1,-1),(1,-1),(1,1),(-1,1),(-1,-1)])
    rows = [(-21, point(0,0)), (7, line((-2,0),(2,0))), (100, square),
            (999, point(1,0)), (55, point(3,3)), (77, polygon()),
            (12, line((0,-2),(0,2))), (300, struct.pack('<BII',1,6,1)+square),
            (400, None),
            (600, point(1e200,0)), (601, line((1e200,-1),(1e200,1))),
            (602, point(5e-324,0)), (603, point(0,0)),
            (604, line((1,1),(2,2)))]
    pairs = [(-21,7),(7,-21),(7,100),(100,7),(999,100),(100,999),(55,100),
             (7,12),(12,7),(77,100),(300,999),(-21,603),(-21,55),
             (604,100),(-21,7)]
    return rows, ''.join(f'{a}\t{b}\n' for a,b in pairs)


def point_inputs():
    point = lambda x, y: struct.pack('<BIdd', 1, 1, x, y)
    rectangle = lambda lo, hi: polygon([(lo,lo),(hi,lo),(hi,hi),(lo,hi),(lo,lo)])
    points = [(-21, point(0,0)), (7, point(1,0)), (999, point(2,2)),
              (55, point(3,3)), (12, point(.5,.5)), (99, point(0,3)),
              (300, point(1e50,1e50)), (400, point(0,0)), (403, point(1+1e-10,0)), (401, None),
              (402, point(math.nan,math.nan))]
    regions = [(100, rectangle(-1,1)),
               (101, polygon([(-4,-4),(4,-4),(4,4),(-4,4),(-4,-4)],
                             [(-1,-1),(-1,1),(1,1),(1,-1),(-1,-1)])),
               (102, rectangle(-2**-80,2**-80)),
               (103, rectangle(9e49,1.1e50)), (104, polygon()), (105, None), (107, rectangle(-1,1)),
               (106, rectangle(100,110))]
    return points, regions


def relate_inputs():
    def square(lo,hi):
        return polygon([(lo,lo),(hi,lo),(hi,hi),(lo,hi),(lo,lo)])
    def subdivide(points,n=256):
        return [(a[0]+(b[0]-a[0])*k/n,a[1]+(b[1]-a[1])*k/n)
                for a,b in zip(points,points[1:]) for k in range(n)]+points[-1:]
    octagon=[(-8,-4),(-4,-8),(4,-8),(8,-4),(8,4),(4,8),(-4,8),(-8,4),(-8,-4)]
    large=polygon(subdivide(octagon))
    hole=polygon(octagon,[(-2,-2),(-2,2),(2,2),(2,-2),(-2,-2)])
    # Every vertex is dyadic; subdividing preserves the original polygon exactly.
    rows=[(-21,square(-16,16)),(7,square(-1,1)),(100,large),
          (999,polygon([(8,-4),(12,-4),(12,4),(8,4),(8,-4)])),
          (55,polygon([(4,-4),(12,-4),(12,4),(4,4),(4,-4)])),
          (77,polygon()),(12,hole),(300,struct.pack('<BII',1,6,2)+square(-20,-18)+square(18,20)),
          (400,None),(403,polygon(list(reversed(octagon)))),(404,large),
          (405,polygon(subdivide([(x+32,y) for x,y in octagon]))),
          (406,polygon(subdivide([(x+2,y) for x,y in octagon]))),
          (407,square(100,110)),
          (408,struct.pack('<BII',1,6,2)+square(-4,0)+square(0,4)),
          (409,polygon([(-3,-1),(1,-1),(1,1),(-3,1),(-3,-1)])),
          (600,polygon([(2.**500,0),(2.**501,0),(2.**501,1),(2.**500,1),(2.**500,0)])),
          (601,polygon([(2.**-500,0),(2.**-499,0),(2.**-499,1),(2.**-500,1),(2.**-500,0)]))]
    pairs=[(-21,7),(7,-21),(100,7),(7,100),(100,100),(100,404),(100,403),
           (100,999),(999,100),(100,55),(55,100),(12,7),(7,12),(12,55),(55,12),
           (300,100),(100,300),(100,405),(405,100),(77,100),(100,77),(77,77),
           (100,406),(100,404),(100,406),(12,12),(408,409),(409,408),
           (-21,7),(-21,7)]
    pairs += [(406,100),(100,404)]*32
    return rows,''.join(f'{a}\t{b}\n' for a,b in pairs)


def relate_numeric_pairs():
    return '600\t600\n601\t601\n'


def relate_null_pairs():
    return '400\t100\n100\t400\n400\t400\n'


def stored_capture(directory):
    return (directory/'capture.sql').read_bytes().decode()


def check_replay(directory):
    rows, pairs = replay_inputs()
    oracle_manifest.check(directory, json.loads((directory/'manifest.json').read_text()),
        rendered={'rows.tsv': rows_text(rows).encode(), 'pairs.tsv': pairs.encode()},
        capture=stored_capture(directory), fields={'generator': PRODUCER, 'kind': 'supplied-pair-replay'})
    print('stored replay fixture and occurrence inputs match')


def check_smoke(directory):
    oracle_manifest.check(directory, json.loads((directory/'manifest.json').read_text()),
        rendered={'rows.tsv': rows_text(smoke_rows()).encode()},
        capture=stored_capture(directory), fields={'generator': PRODUCER, 'kind': 'region-pair-coverage-smoke'})
    print('stored smoke fixture and rendered inputs match')


def check_point(directory):
    points, regions = point_inputs()
    oracle_manifest.check(directory, json.loads((directory/'manifest.json').read_text()),
        rendered={'rows.tsv': rows_text(points+regions).encode()},
        capture=stored_capture(directory),
        fields={'generator': PRODUCER, 'kind': 'point-group-replay', 'point_rows': len(points)})
    print('stored Point/Region fixture and complete source roles match')


def check_relate(directory):
    rows, pairs = relate_inputs()
    oracle_manifest.check(directory, json.loads((directory/'manifest.json').read_text()),
        rendered={'rows.tsv': rows_text(rows).encode(), 'pairs.tsv': pairs.encode(),
                  'numeric-pairs.tsv': relate_numeric_pairs().encode(), 'null-pairs.tsv': relate_null_pairs().encode()},
        capture=stored_capture(directory), fields={'generator': PRODUCER, 'kind': 'areal-relation-replay'})
    print('stored areal relation source domains and occurrences match')


def check_relate_source(identity, receipt):
    payload = identity.read_bytes()
    entries = [line.split() for line in payload.decode().splitlines()]
    if (not entries or any(len(row)!=2 or not re.fullmatch('[a-f0-9]{64}',row[1]) for row in entries)
            or len({row[0] for row in entries})!=len(entries)):
        raise ValueError('invalid relation source inventory')
    frozen = json.loads(receipt.read_text())
    expected = frozen.get('source_sha256') if isinstance(frozen,dict) else None
    actual = hashlib.sha256(payload).hexdigest()
    if not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected) or actual!=expected:
        raise ValueError('relation source identity differs from retained receipt')
    print(f'relation source identity matches retained receipt: {actual}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-relate-source', type=Path, required=True,
                        help='check a built source inventory against a retained study receipt')
    parser.add_argument('--source-receipt', type=Path, required=True, help='retained JSON receipt with source_sha256')
    args = parser.parse_args()
    check_relate_source(args.check_relate_source, args.source_receipt)


if __name__ == '__main__':
    main()
