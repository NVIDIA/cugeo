# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerates exact_wide_pg17.tsv: random exact numeric operand pairs of up to
154 digits, and hand-picked carries and limits, with PostgreSQL 17 numeric
results of + - * / %, < and = (as text) and float8 of a.

Usage: python3 generate.py | psql -At -F "<tab>" > pg.log; python3 generate.py --assemble pg.log
"""
import sys

import random
random.seed(20261003)
def num(digits, scale, neg):
    d = random.randint(10**(digits-1), 10**digits - 1) if digits > 0 else 0
    # sprinkle zeros runs
    if random.random() < 0.2: d = d // 10**random.randint(0, max(0,digits-1)) * 10**random.randint(0, 5)
    s = str(d).rjust(scale + 1, '0')
    text = s if scale == 0 else s[:-scale] + '.' + s[-scale:]
    return ('-' if neg and d != 0 else '') + text
cases = []
for i in range(160):
    da = random.choice([1, 5, 19, 20, 37, 38, 39, 40, 57, 76, 77, 100, 150, 154])
    db = random.choice([1, 2, 9, 10, 19, 20, 38, 39, 40, 60, 77, 78, 120, 154])
    sa = random.randint(0, min(da + 10, 60)); sb = random.randint(0, min(db + 10, 60))
    a = num(da, sa, random.random() < 0.4); b = num(db, sb, random.random() < 0.4)
    if random.random() < 0.05: b = '0'
    if random.random() < 0.05: b = a
    cases.append((a, b))
# hand cases: carries, equal leading digits, exact powers
cases += [('9'*154, '1'), ('9'*154, '0.1'), ('-' + '9'*154, '-' + '9'*154), ('1' + '0'*153, '1' + '0'*153),
          ('12345678901234567890123456789012345678901234567890', '0.00000000000000000001'),
          ('0.' + '0'*99 + '1', '1'), ('1', '3'), ('2', '3'), ('-1', '7'), ('1' + '0'*76, '7'),
          ('170141183460469231731687303715884105728', '18446744073709551616'),
          ('340282366920938463463374607431768211456', '340282366920938463463374607431768211455')]
# a difference that fits 154 digits although an operand at the common scale
# passes 512 bits (2^512 / 10^10 + 12345 at scale 0, 10^154 - 8 at scale 10)
_a, _b = str(2**512 // 10**10 + 12345), str(10**154 - 8)
_b = _b[:-10] + '.' + _b[-10:]
cases += [(_a, _b), (_a, '-' + _b), ('-' + _a, '-' + _b), ('-' + _a, _b)]
OPS = ['add', 'sub', 'mul', 'div', 'mod', 'lt', 'eq', 'f8']
if len(sys.argv) == 3 and sys.argv[1] == '--assemble':
    results, op = {}, None
    for line in open(sys.argv[2]):
        line = line.rstrip('\n')
        if line.startswith('=='):
            op = line[2:]
            results[op] = {}
        elif op and '\t' in line:
            i, v = line.split('\t', 1)
            results[op][int(i)] = v
    with open('exact_wide_pg17.tsv', 'w') as out:
        out.write('# a\tb\t' + '\t'.join(OPS) + '  (PostgreSQL 17; ERROR: <message> for a raised error)\n')
        for i, (a, b) in enumerate(cases):
            out.write('\t'.join([a, b] + [results[o][i] for o in OPS]) + '\n')
    sys.exit(0)
with sys.stdout as f:
    f.write("CREATE TEMP TABLE c(i int, a numeric, b numeric);\n")
    for i, (a, b) in enumerate(cases): f.write(f"INSERT INTO c VALUES ({i}, {a}, {b});\n")
    for op, expr in [('add', 'a + b'), ('sub', 'a - b'), ('mul', 'a * b'), ('div', 'a / b'), ('mod', 'a % b'), ('lt', "(a < b)::text"), ('eq', "(a = b)::text"), ('f8', 'a::float8')]:
        f.write(f"\\echo =={op}\n")
        f.write(f"CREATE OR REPLACE FUNCTION pg_temp.f_{op}(a numeric, b numeric) RETURNS text AS $$ BEGIN RETURN ({expr})::text; EXCEPTION WHEN OTHERS THEN RETURN 'ERROR: ' || SQLERRM; END $$ LANGUAGE plpgsql;\n")
        f.write(f"SELECT i, pg_temp.f_{op}(a, b) FROM c ORDER BY i;\n")
