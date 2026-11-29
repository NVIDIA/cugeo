# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU typed-parser qualification against a frozen external oracle.

Run before the GPU corpus. Exact metadata records and numeric bits come from
an independently frozen parser; NumPy supplies decimal conversion controls.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np


def tripwire(*args, **kwargs):
    raise AssertionError('ElementTree invoked by candidate physical metadata')


ET.parse = ET.fromstring = ET.XML = ET.XMLParser = tripwire


def viewing(x, y=None, count=None):
    y = x if y is None else y
    count = len(x.split()) if count is None else count
    return (f'<Gipp><SPECIFIC_HEADER><VERSION_NUMBER>é &amp; α</VERSION_NUMBER></SPECIFIC_HEADER>'
            f'<DATA><BAND_ID>1</BAND_ID><VIEWING_DIRECTIONS_LIST tdi_config="12">'
            f'<VIEWING_DIRECTIONS detector_id="04"><NB_OF_PIXELS>{count}</NB_OF_PIXELS>'
            f'<TAN_PSI_X_LIST>{x}</TAN_PSI_X_LIST><TAN_PSI_Y_LIST>{y}</TAN_PSI_Y_LIST>'
            '</VIEWING_DIRECTIONS></VIEWING_DIRECTIONS_LIST></DATA></Gipp>')


def parse_view(payload):
    return gipp.parse_viewing_directions(gipp.parse_gipp(payload, 'GIP_VIEDIR'))


def fails(call, status):
    try:
        call()
    except Exception as error:
        assert getattr(error, 'status', None) == status, (type(error).__name__, str(error), status)
    else:
        raise AssertionError(f'expected native status {status}')


def synthetic():
    results = []
    rng = np.random.default_rng(1869)
    values = rng.integers(0, np.iinfo(np.uint64).max, 10000, dtype=np.uint64).view(np.float64)
    values = values[np.isfinite(values)]
    tokens = ' '.join(format(float(v), '.17g') for v in values)
    for text in (tokens, '-0 +0 0.0 -0.0', 'nan -nan +NaN inf -inf', '1_0 2_0',
                 '5e-324 2.4703282292062327e-324 -5e-324',
                 '1.00000000000000011102230246251565404236316680908203125', '1e400 -1e400', ''):
        expected = np.array(text.split(), dtype=np.float64)
        actual = parse_view(viewing(text).encode()).lists[0].detectors['04'].tan_psi_x
        assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
        results.append(dict(check='NumPy decimal bits', values=actual.size))
    for text in ('1.25 garbage', '1e', '--1', '0x1p0', '1__0', '_1', '1_'):
        fails(lambda: parse_view(viewing(text).encode()), 4)
        results.append(dict(check='invalid decimal', input=text, status=4))
    for text in ('１.０ ٢.٠',):
        fails(lambda: parse_view(viewing(text).encode()), 5)
        results.append(dict(check='unsupported Unicode decimal syntax', status=5))
    for count, status in ((1, 5), (3, 4), (-1, 5)):
        fields = gipp.parse_gipp(viewing('1 2', count=count).encode(), 'GIP_VIEDIR')
        assert fields['band_index'] == 1 and fields['data_status'] == status and fields['data'] is None
        fails(lambda: gipp.parse_viewing_directions(fields), status)
        results.append(dict(check='array count', count=count, status=status))
    for encoding in ('utf-8', 'utf-16', 'iso-8859-1'):
        body = viewing('1 -0').replace('α', 'ø')
        body = ('<?xml version="1.0" encoding="'+encoding+'"?>'+body).encode(encoding)
        value = parse_view(body)
        assert value.version == 'é & ø'
        results.append(dict(check='encoding', encoding=encoding))
    for encoding in ('utf-16-le', 'utf-16-be'):
        payload = ('<?xml version="1.0" encoding="utf-16"?>'+viewing('1 -0')).encode(encoding)
        assert parse_view(payload).version == 'é & α'
        payload = ('<?xml version="1.0" encoding="utf-8"?>'+viewing('1 -0')).encode(encoding)
        fails(lambda: parse_view(payload), 2)
        payload = ('<?xml version="1.0" encoding="'+encoding+'"?>'+viewing('1 -0')).encode(encoding)
        fails(lambda: parse_view(payload), 5)
        results.append(dict(check='UTF-16 byte order, declaration consistency and unsupported encoding label', encoding=encoding))
    body = viewing('1 -0').replace('<Gipp>', '<Gipp xmlns="urn:probe">')
    assert parse_view(body.encode()).version == 'é & α'
    for body in (
        '<!DOCTYPE Gipp [<!ENTITY nums "1 -0">]>'+viewing('&nums;', count=2),
        '<!DOCTYPE Gipp [<!ENTITY block "<BAND_ID>1</BAND_ID>">]>'+viewing('1 -0').replace('<BAND_ID>1</BAND_ID>', '&block;'),
    ):
        value = parse_view(body.encode())
        assert value.band_index == 1 and value.lists[0].detectors['04'].tan_psi_x.tobytes() == np.array([1., -0.]).tobytes()
    body = viewing('1 -0').replace('>1 -0<', '>1<!--comment-->e2 -0<')
    assert parse_view(body.encode()).lists[0].detectors['04'].tan_psi_x.tobytes() == np.array([100., -0.]).tobytes()
    body = viewing('1 -0').replace('>é &amp; α<', '><!--leading-->é &amp; α<')
    assert parse_view(body.encode()).version == 'é & α'
    results.append(dict(check='namespaces, escaped text, comments and internal text/markup entities'))
    for body in (b'<WrongRoot/>', b'<Gipp><a></Gipp>', b'<Gipp a="1" a="2"/>',
                 b'<Gipp><x:missing/></Gipp>', b'<Gipp>\x00</Gipp>', b'<Gipp/> trailing',
                 b'<Gipp>&undefined;</Gipp>'):
        fails(lambda: native.parse_metadata(body, 1), 4 if body == b'<WrongRoot/>' else 2)
        results.append(dict(check='malformed complete document or kind', payload=body.hex()))
    fails(lambda: parse_view(viewing('1').replace('<BAND_ID>1</BAND_ID>', '').encode()), 3)
    fails(lambda: native.parse_metadata(b'<Level-1B_DataStrip_ID/>', 1), 3)
    fails(lambda: parse_view(viewing('1').replace('<BAND_ID>1</BAND_ID>', '<BAND_ID>9223372036854775808</BAND_ID>').encode()), 5)
    fields = gipp.parse_gipp(b'<Gipp><SPECIFIC_HEADER><VERSION_NUMBER>v</VERSION_NUMBER></SPECIFIC_HEADER></Gipp>', 'GIP_VIEDIR')
    assert gipp.gipp_version(fields, 'GIP_VIEDIR') == 'v'
    fails(lambda: gipp.parse_viewing_directions(fields), 3)
    results.append(dict(check='missing, integer range and header-before-value errors'))
    _, parse, view, release = native._functions()
    owner = ct.c_void_p(123)
    assert parse(None, 0, 1, ct.byref(owner)) == 1 and owner.value is None
    assert parse(b'<x/>', 4, 0, ct.byref(owner)) == 1 and owner.value is None
    assert parse(b'<x/>', 4, 1, None) == 1
    raw = viewing('1 -0').encode()
    assert parse(raw, len(raw), 3, ct.byref(owner)) == 0 and owner.value
    try:
        v, m = native._View(), native._Metrics()
        assert view(owner, ct.c_size_t(-1), ct.byref(v), ct.byref(m)) == 1
        assert v.data is None and m.parse_count == 0
        assert view(owner, 0, ct.byref(v), ct.byref(m)) == 0 and m.parse_count == 1
    finally:
        release(owner)
    release(None)
    owned = parse_view(raw).lists[0].detectors['04'].tan_psi_x
    for _ in range(100):
        parse_view(viewing('3 4').encode())
    assert owned.tobytes() == np.array([1., -0.]).tobytes() and owned.flags.owndata
    results.append(dict(check='ABI argument clearing, bounds, lifetime and repeated release cycles'))
    return results


def authentic(oracle, output, workload, root):
    extractor = oracle / 'extract_records.py'
    candidate = output.parent / (output.stem + '-records')
    runner = output.parent / (output.stem + '-tripwire.py')
    runner.write_text('import xml.etree.ElementTree as ET, runpy, sys\n'
                      'def fail(*a, **k): raise AssertionError("candidate invoked ElementTree")\n'
                      'ET.parse=ET.fromstring=ET.XML=ET.XMLParser=fail\n'
                      'script=sys.argv.pop(1)\nrunpy.run_path(script,run_name="__main__")\n')
    commands = [
        [sys.executable, str(runner), str(extractor), 'extract', '--source-root', str(root),
         '--library', os.environ['CUGEO_LOCAL_METADATA_LIBRARY'], '--workload', str(workload), '--output', str(candidate)],
        [sys.executable, str(extractor), 'compare', str(oracle/'expected'), str(candidate)],
    ]
    records = []
    for argv in commands:
        result = subprocess.run(argv, capture_output=True, text=True)
        records.append(dict(argv=argv, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        assert result.returncode == 0, records[-1]
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--oracle', type=Path, required=True)
    p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--control-root', type=Path, required=True,
                   help='Immutable external archive supplying test-only metadata adapters')
    a = p.parse_args()
    assert a.control_root.resolve() != Path(__file__).resolve().parent
    sys.path.insert(0, str(a.control_root.resolve()))
    global native, l1b, gipp
    from physical.metadata import native
    from physical.metadata import sentinel2_l1b as l1b, sentinel2_gipp as gipp
    assert not a.output.exists()
    checks = synthetic()
    commands = authentic(a.oracle, a.output, a.workload, a.control_root.resolve().parents[2])
    runtime = Path(__file__).resolve().parent / 'physical'
    violations = [str(p) for p in runtime.rglob('*.py') if any(t in p.read_text() for t in ('ElementTree', 'geometry_xml', 'float_values'))]
    assert not violations, violations
    assert native.stats['documents'] and all(d['parse_count'] == 1 and d['numeric_bytes'] == d['numeric_copied_bytes'] for d in native.stats['documents'])
    a.output.write_text(json.dumps(dict(passed=True, checks=checks, commands=commands,
        metadata_cpu_stats=native.stats, source_scan=violations, tier='on-demand CPU parser qualification'), indent=2)+'\n')
    print('host metadata controls pass', len(checks), flush=True)


if __name__ == '__main__':
    main()
