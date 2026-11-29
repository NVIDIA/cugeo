# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission and complete-comparison prerequisites shared by local measurements."""
import json
import os
from pathlib import Path

BANDS = ('B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07',
         'B08', 'B8A', 'B09', 'B10', 'B11', 'B12')


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def eligible(path):
    proof = load(path)
    assert proof['complete'] and proof['passed'], 'full correctness must pass first'
    entries = proof['entries']
    assert len(entries) == 260 and len({(e['id'], e['band'], e['filter']) for e in entries}) == 260
    assert len({e['id'] for e in entries}) == 10
    assert {e['filter'] for e in entries} == {'nearest', 'bilinear'}
    assert {(e['id'], e['band'], e['filter']) for e in entries} == {
        (identifier, band, mode) for identifier in {e['id'] for e in entries}
        for band in BANDS for mode in ('nearest', 'bilinear')}
    assert all(e['passed'] and e['full_pixels'] > 0 for e in entries)
    assert all(len(e['native_records']) == 2 and all(r['passed'] for r in e['native_records'])
               and e['reference_pair_record']['passed'] for e in entries)
    assert all({e['band'] for e in entries if e['id'] == identifier} == set(BANDS)
               for identifier in {e['id'] for e in entries})
    admission = json.loads(os.environ.get('CUGEO_GPU_HELD', '[]'))
    assert any(e.get('exclusive') and e.get('quiet') for e in admission), 'use exclusive quiet GPU admission'
