# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier supplied-pair protocol, oracle and refusal checks; no live reference needed."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

probe, fixture = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
expected = [tuple(map(int, row.split())) for row in (fixture/'oracle.tsv').read_text().splitlines()]
if not expected:
    raise AssertionError('empty stored replay oracle')
checks = 0
with tempfile.TemporaryDirectory(prefix='coverage-replay-') as temp:
    root = Path(temp)
    output = root/'output.tsv'

    def run(pairs, oracle=None, *, page=3, code=0, rows=None):
        global checks
        command = [str(probe), str(rows or fixture/'rows.tsv'), str(output), 'replay', str(page), str(pairs)]
        if oracle is not None:
            command.append(str(oracle))
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode != code:
            raise AssertionError((command, result.returncode, code, result.stdout, result.stderr))
        checks += 1
        if code == 1:
            return []
        with output.open() as stream:
            return list(csv.DictReader(stream, delimiter='\t'))

    for page in (1, 3, 65536):
        result = run(fixture/'pairs.tsv', fixture/'oracle.tsv', page=page)
        observed = [(int(r['left']), int(r['right']), int(r['intersects'])) for r in result]
        assert observed == expected
        assert [int(r['occurrence']) for r in result] == list(range(len(expected)))
        assert all(r['replay_status'] == '0' and r['replay'] == r['intersects'] for r in result)
        assert int(result[0]['replay_segment_tests']) > 0
        assert any(int(r['replay_ray_edges']) > 0 for r in result)
    for pairs in (fixture/'pairs.tsv', fixture/'oracle.tsv'):
        result = run(pairs)
        assert [(int(r['left']),int(r['right']),int(r['intersects'])) for r in result] == expected

    for text, status in [('400\t100\n',2),
                         ('600\t601\n',4), ('602\t7\n',4), ('600\t100\n',4)]:
        pairs = root/'refused.tsv'
        pairs.write_text(text)
        result = run(pairs, code=2)
        assert len(result) == 1 and int(result[0]['replay_status']) == status
        assert all(result[0][key] == '-1' for key in ('intersects','replay','replay_ray_edges','replay_segment_tests'))

    source = dict(line.split() for line in (fixture/'rows.tsv').read_text().splitlines())
    for family, key in ((4, '-21'), (5, '7')):
        unsupported = root/'unsupported.tsv'
        unsupported.write_text(f'500\t01{family:02x}00000001000000'+source[key]+'\n')
        pairs = root/'unsupported-pairs.tsv'
        pairs.write_text('500\t500\n')
        result = subprocess.run([str(probe),str(unsupported),str(output),'replay','3',str(pairs)],
                                text=True,capture_output=True)
        assert result.returncode == 2, (result.returncode,result.stdout,result.stderr)
        checks += 1

    pairs, oracle = root/'bad.tsv', root/'oracle.tsv'
    for text in ('', '999999\t7\n', '-21\t7\t2\n', '-21\t7\t0\n', '-21\t7\n7\t100\t1\n'):
        pairs.write_text(text)
        run(pairs, code=1)
    for text in ('', '7\t-21\t1\n', '-21\t7\t1\n-21\t7\t1\n', '-21\t7\t2\n'):
        pairs.write_text('-21\t7\n')
        oracle.write_text(text)
        run(pairs, oracle, code=1)
    run(fixture/'oracle.tsv', fixture/'oracle.tsv', code=1)
    duplicated = root/'duplicate-rows.tsv'
    duplicated.write_text((fixture/'rows.tsv').read_text() + (fixture/'rows.tsv').read_text().splitlines()[0]+'\n')
    run(fixture/'pairs.tsv', rows=duplicated, code=1)
print(f'{checks} supplied-pair protocol/oracle/refusal runs passed; {len(expected)} exact oracle occurrences per positive run')
