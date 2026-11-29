# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier full-domain point-group replay checks against stored reference answers."""
import csv
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

probe, fixture = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
source = [line.split() for line in (fixture/'rows.tsv').read_text().splitlines()]
point_rows = json.loads((fixture/'manifest.json').read_text())['point_rows']
expected = [tuple(map(int, line.split())) for line in (fixture/'oracle.tsv').read_text().splitlines()]
locations = [tuple(map(int, line.split())) for line in (fixture/'locations.tsv').read_text().splitlines()]
assert expected and [(a,b) for a,b,_ in expected] == [(a,b) for a,b,_ in locations]
checks = 0

with tempfile.TemporaryDirectory(prefix='point-replay-') as temporary:
    root = Path(temporary)
    output = root/'output.tsv'

    def run(*, pairs=None, rows=None, split=point_rows, quantum=65536, srid=0, code=0, predicate='intersects'):
        global checks
        command = [str(probe),'--srid',str(srid),'--point-predicate',predicate,str(rows or fixture/'rows.tsv'),str(output),
                   'point-replay',str(quantum),str(pairs or fixture/'oracle.tsv'),str(split)]
        result = subprocess.run(command, text=True, capture_output=True)
        assert result.returncode == code, (command,result.returncode,code,result.stdout,result.stderr)
        checks += 1
        if code == 1:
            return []
        with output.open() as stream:
            records = list(csv.DictReader(stream, delimiter='\t'))
        if code == 0:
            # The study contract retains every Region source occurrence in preparation.
            count = re.findall(r' region_rows=(\d+) ',result.stdout)
            assert count == [str(len(source)-point_rows)], result.stdout
        return records

    for quantum in (1,3,65536):
        records = run(quantum=quantum)
        assert [(int(r['left']),int(r['right']),int(r['intersects'])) for r in records] == expected
        assert [(int(r['left']),int(r['right']),int(r['replay_location'])) for r in records] == locations
        assert [int(r['occurrence']) for r in records] == list(range(len(expected)))
        assert all(r['replay_status']=='0' and r['replay']==r['intersects'] for r in records)
        assert any(int(r['replay_covered'])>0 for r in records)
        assert any(int(r['replay_ray_edges'])>0 for r in records)
        assert any(int(r['replay_edge_skips'])>0 for r in records)
        assert all(int(r['replay_segment_tests'])==0 for r in records)
        assert any(r['replay_grid']=='0' and int(r['replay_ray_edges'])>0 for r in records)
        assert all(r['replay_covered']=='0' and int(r['replay_ray_edges'])>0
                   for r in records if r['replay_location']=='1')

    predicates = {'intersects': lambda loc: loc!=0, 'within': lambda loc: loc==2,
                  'coveredby': lambda loc: loc!=0, 'touches': lambda loc: loc==1}
    for predicate, truth in predicates.items():
        records = run(predicate=predicate)
        assert [(int(r['left']),int(r['right']),int(r['intersects'])) for r in records] == expected
        assert [int(r['replay_predicate']) for r in records] == [int(truth(loc)) for _,_,loc in locations]
        assert any(r['replay_candidate']=='1' and r['replay_refinement']=='0' for r in records) == (
            predicate in ('within','coveredby'))

    pairs = root/'pairs.tsv'
    original = (fixture/'oracle.tsv').read_text().splitlines()
    repeated = [original[-1],*original,original[0],original[0]]
    pairs.write_text('\n'.join(repeated)+'\n')
    records = run(pairs=pairs)
    assert [(int(r['left']),int(r['right']),int(r['intersects'])) for r in records] == [
        tuple(map(int,line.split())) for line in repeated]

    # A common explicit CRS changes neither XY nor planar topology; the decoder validates it.
    def with_srid(hex_wkb, srid):
        if hex_wkb == 'NULL':
            return hex_wkb
        payload = bytes.fromhex(hex_wkb)
        family = struct.unpack_from('<I',payload,1)[0]
        return (struct.pack('<BII',1,family|0x20000000,srid)+payload[5:]).hex()

    crs_rows = root/'srid.tsv'
    crs_rows.write_text(''.join(f'{key}\t{with_srid(payload,4326)}\n' for key,payload in source))
    records = run(rows=crs_rows,srid=4326)
    assert [(int(r['left']),int(r['right']),int(r['intersects'])) for r in records] == expected
    run(rows=crs_rows,srid=0,code=1)
    mixed = [[key,with_srid(payload,4326)] for key,payload in source]
    mixed[0][1] = with_srid(source[0][1],3857)
    crs_rows.write_text(''.join(f'{key}\t{payload}\n' for key,payload in mixed))
    run(rows=crs_rows,srid=4326,code=1)
    unused = source[-1][0]
    pairs.write_text('\n'.join(line for line in original if line.split()[1] != unused)+'\n')
    run(pairs=pairs)
    mixed = [[key,with_srid(payload,4326)] for key,payload in source]
    mixed[-1][1] = with_srid(source[-1][1],3857)
    crs_rows.write_text(''.join(f'{key}\t{payload}\n' for key,payload in mixed))
    run(rows=crs_rows,pairs=pairs,srid=4326,code=1)

    for split in (0,len(source),len(source)+1,point_rows-1,point_rows+1,'-1','1tail'):
        run(split=split,code=1)
    run(quantum=0,code=1)
    run(quantum='3tail',code=1)
    run(predicate='unknown',code=1)
    for text in ('', '\n'.join(original[1:])+'\n', original[0].rsplit('\t',1)[0]+'\t2\n',
                 original[0].rsplit('\t',1)[0]+'\t'+str(1-expected[0][2])+'\n'+'\n'.join(original[1:])+'\n',
                 f'{source[-1][0]}\t{source[0][0]}\n'):
        pairs.write_text(text)
        run(pairs=pairs,code=1)

    duplicate = root/'duplicate.tsv'
    duplicate.write_text((fixture/'rows.tsv').read_text()+ '\t'.join(source[0])+'\n')
    run(rows=duplicate,code=1)
    pairs.write_text(f'{source[point_rows-2][0]}\t{source[point_rows][0]}\n'+
                    '\n'.join('\t'.join(line.split()[:2]) for line in original)+'\n')
    records = run(pairs=pairs,code=2)
    assert records[0]['replay_status']=='2'
    assert all(records[0][key]=='-1' for key in ('intersects','replay','replay_ray_edges','replay_edge_skips'))

    unsafe = root/'unsafe.tsv'
    numeric_pairs = root/'numeric-pairs.tsv'
    numeric_pairs.write_text('\n'.join('\t'.join(line.split()[:2]) for line in original)+'\n')
    changed = [row[:] for row in source]
    for x in (1e200,1e-200):
        changed[0][1] = struct.pack('<BIdd',1,1,x,0).hex()
        unsafe.write_text(''.join(f'{key}\t{payload}\n' for key,payload in changed))
        records = run(rows=unsafe,pairs=numeric_pairs,code=2)
        assert all(r['replay_status']=='4' and r['replay_ray_edges']=='-1' for r in records)

print(f'{checks} full-domain Point/Region protocol checks passed; stored oracle has {len(expected)} occurrences')
