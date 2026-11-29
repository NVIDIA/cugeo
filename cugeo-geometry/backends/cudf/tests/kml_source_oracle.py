# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare KML public source reads with every full row in the pinned corpus.

Takes a native driver, fixture root and case name (or invalid). Each positive
case exercises full and empty ranges; the ordinary case also reads one/three
row chunks. Native output is read after releasing the source. No live format
reference or GPU decoder is used to compute expectations. Requests share one
`--serve` process of the native driver; the sanitizer group starts a process per
request. The bounded-work case reads the driver's count of device steps and host-decoded metadata bytes per open
and requires it to grow at most linearly, up to a logarithmic factor, with each
family's repeated unit; the sanitize-work case checks the same families' results
at one small scale under a sanitizer.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
import pyexpat

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))
import kml_file_fixture
from geometry_makevalid_oracle import decode

KML = '{http://www.opengis.net/kml/2.2}'
# Doubling a family's unit multiplies linear work by 2 and n log n work by 2(1 + 1/log2 n); quadratic
# work by 4.
GROWTH = 2.5
# Markup recognition steps over each byte in its candidate's scan, in that tag's name or attribute
# parse, and in at most one comment scan (contracts/kml.md).
LINEAR_STEPS_PER_BYTE = 3
# Large enough that the attribute and declaration sorts span several CUB merge-sort tiles.
SANITIZE_SCALE = 1024
TYPES = {'object': (5, None), 'int32': (2, 'i'), 'int64': (3, 'q'), 'bool': (1, '?'), 'float64': (4, 'd')}


def geometry_matches(actual, expected, tolerance):
    def compare(a, b):
        if a is None or b is None: return a is b
        if a[:3] != b[:3]: return False
        def coordinates(x, y, depth):
            if len(x) != len(y): return False
            if depth: return all(coordinates(u, v, depth - 1) for u, v in zip(x, y, strict=True))
            for u, v in zip(x, y, strict=True):
                u, v = struct.unpack('>d', bytes.fromhex(u))[0], struct.unpack('>d', bytes.fromhex(v))[0]
                if math.isnan(u) and math.isnan(v): continue
                if not math.isclose(u, v, rel_tol=4e-15, abs_tol=tolerance): return False
            return True
        if a[0] < 4: return coordinates(a[3], b[3], a[0] - 1)
        return len(a[3]) == len(b[3]) and all(compare(x, y) for x, y in zip(a[3], b[3], strict=True))
    return compare(decode(None if actual == '-' else actual), decode(expected))


class Server:
    """One `--serve` process of the native driver answering every request."""
    def __init__(self, executable):
        self.errors = tempfile.TemporaryFile('w+')
        self.process = subprocess.Popen([str(executable), '--serve'], text=True, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.errors)

    def request(self, args):
        assert all('\t' not in a and '\n' not in a for a in args), args
        try:
            self.process.stdin.write('\t'.join(args) + '\n')
            self.process.stdin.flush()
        except BrokenPipeError:
            raise self.ended(args, []) from None
        lines = []
        for line in self.process.stdout:
            line = line.rstrip('\n')
            if line.startswith('END '): return lines, int(line[4:])
            lines.append(line)
        raise self.ended(args, lines)

    def ended(self, args, lines):
        try: code = self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            code = 'killed after 60 s'
        return AssertionError(('native process ended', code, args, lines, self.stderr()))

    def stderr(self):
        self.errors.seek(0)
        return self.errors.read()

    def close(self):
        self.process.stdin.close()
        code = self.process.wait()
        assert code == 0, ('native process exit', code, self.stderr())
        self.errors.close()


SERVERS = {}


def run(executable, path, layer, first, count, geometry, fields):
    mode = str(int(geometry)) if isinstance(geometry, bool) else geometry
    args = [str(path), layer, str(first), str(count), mode, *fields]
    if executable in SERVERS:
        output, code = SERVERS[executable].request(args)
        stderr = SERVERS[executable].stderr() if code else ''
    else:
        result = subprocess.run([str(executable), *args], capture_output=True, text=True, check=False)
        output, code, stderr = result.stdout.splitlines(), result.returncode, result.stderr
    assert code == 0, (path.name, layer, first, count, output, stderr)
    return output


def cell(kind, value):
    if value is None: return '-'
    code = TYPES[kind][1]
    if code:
        if kind in ('int32', 'int64'): value = int(value)
        return struct.pack('<' + code, value).hex()
    return value.encode().hex()


def rejection_cases(executable, small=False):
    fields = [('id', 'object'), ('Name', 'object'), ('ordinal', 'int32'), ('label', 'object')]
    checked = 0
    with tempfile.TemporaryDirectory(prefix='kml-demand-') as directory:
        for case in kml_file_fixture.rejection_inputs():
            if small and case['name'] != 'mixed-0': continue
            path = Path(directory) / (case['name'] + '.kml')
            path.write_text(case['xml'])
            if case['fatal'] is not None:
                output = run(executable, path, 'Demand', 0, 'all', 'admit', ['Name'])
                assert [line for line in output if line.startswith('STATUS ')] == [f"STATUS {case['fatal']}"], (case, output)
                checked += 1
                continue
            rows = case['rows']
            ranges = [(0, len(rows))] if small else [(0, len(rows)), *[(i, 1) for i in range(len(rows))]]
            for first, count in ranges:
                output = run(executable, path, 'Demand', first, count, 'admit', [name for name, _ in fields])
                assert 'PASS' in output, output
                selected = rows[first:first + count]
                for column, (name, kind) in enumerate(fields):
                    wanted = [f'V {column} {i} ' + cell(kind, row[name]) for i, row in enumerate(selected)]
                    assert [line for line in output if line.startswith(f'V {column} ')] == wanted, (case['name'], name, output)
                assert [line for line in output if line.startswith('R ')] == [f"R {i} {row['status']}" for i, row in enumerate(selected)], output
                actual = [line.split()[2] for line in output if line.startswith('G ')]
                assert len(actual) == len(selected)
                for got, row in zip(actual, selected, strict=True):
                    assert geometry_matches(got, row['geometry'], 1e-12), (case['name'], row, got)
                assert [line for line in output if line.startswith('N ')] == [
                    f"N {i} " + ('-' if row['npoints'] is None else str(row['npoints'])) for i, row in enumerate(selected)], output
                checked += 1
    return checked


def expected_names(document, layer):
    """Direct Placemark names of the layer by an independent parser, or None when it rejects the XML.
    Raises when the parser runs out of memory, which decides nothing about the XML."""
    try: root = ElementTree.fromstring(document)
    except ElementTree.ParseError as error:
        if error.code == pyexpat.errors.codes[pyexpat.errors.XML_ERROR_NO_MEMORY]: raise
        return None  # fail-open-ok: the caller then requires CUGEO_GEOMETRY_CUDF_IO_ERROR
    containers = [element for element in root.iter() if element.tag in (KML + 'Document', KML + 'Folder')]
    containers = [element for element in containers if element.findtext(KML + 'name') == layer] if layer else [
        element for element in containers if element.find(KML + 'Placemark') is not None]
    assert len(containers) == 1, (layer, containers)
    return [placemark.findtext(KML + 'name') for placemark in containers[0].findall(KML + 'Placemark')]


def bounded_work(executable, small=False):
    """Checks every work family against ElementTree; at full scale also the metered step growth,
    and at the small scale of a sanitizer run only the results."""
    checked = 0
    with tempfile.TemporaryDirectory(prefix='kml-work-') as directory:
        path = Path(directory) / 'work.kml'
        for case in kml_file_fixture.work_inputs((SANITIZE_SCALE,)) if small else kml_file_fixture.work_inputs():
            family, layer, documents, steps = case['family'], case['layer'], case['documents'], []
            for document in documents:
                path.write_text(document)
                names = expected_names(document, layer)
                output = run(executable, path, layer, 0, 'all', False, [] if names is None else ['Name'])
                checked += 1
                if names is None:
                    assert [line for line in output if line.startswith('STATUS ')] == ['STATUS 23'], (family, output)
                else:
                    assert 'PASS' in output, (family, output)
                    assert [line for line in output if line.startswith('V ')] == [
                        f'V 0 {row} ' + cell('object', name) for row, name in enumerate(names)], (family, output)
                if small: continue
                work = [int(line[2:]) for line in output if line.startswith('W ')]
                assert len(work) == 1 and work[0] > 0, (family, output)
                if case['linear']: assert work[0] <= LINEAR_STEPS_PER_BYTE * len(document.encode()), (family, work)
                steps.append(work[0])
            assert all(larger <= GROWTH * smaller for smaller, larger in zip(steps, steps[1:])), (family, steps)
            if not small: print(f'{family}: steps {steps}')
    return checked


def main():
    executable, fixture, selected = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    manifest = kml_file_fixture.check()
    assert fixture.resolve() == kml_file_fixture.FIXTURE.resolve()
    comparisons = 0
    if selected == 'bounded-work': os.environ['CUGEO_KML_WORK_METER'] = '1'
    if selected != 'sanitize-rejections': SERVERS[executable] = Server(executable)
    if selected == 'bounded-work':
        comparisons += bounded_work(executable)
    elif selected == 'sanitize-work':
        comparisons += bounded_work(executable, small=True)
    elif selected == 'sanitize-rejections':
        assert len(sys.argv) == 4, 'unexpected sanitize-rejections arguments'
        comparisons += rejection_cases(executable, small=True)
    elif selected == 'nonregular':
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / 'fifo.kml'
            os.mkfifo(fifo)
            for path in (root / 'missing.kml', root, fifo):
                output = run(executable, path, '', 0, 'all', False, [])
                assert output == ['STATUS 23'], (path, output)
                comparisons += 1
    elif selected == 'changed':
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'namespaces.kml'
            path.write_bytes((fixture / path.name).read_bytes())
            result = subprocess.run([str(executable), str(path), 'Prefix', '0', 'all', 'changed', 'Name'],
                                    capture_output=True, text=True, check=False)
            assert result.returncode == 0, (result.stdout, result.stderr)
            assert result.stdout.splitlines()[-1] == 'STATUS 23', (result.stdout, result.stderr)
        comparisons += 1
    elif selected in ('invalid', 'capabilities'):
        for case in manifest[selected]:
            fields = ['description'] if case['name'] == 'invalid-entity' else ['Name']
            output = run(executable, fixture / case['file'], '', 0, 'all', True, fields)
            assert [line for line in output if line.startswith('STATUS ')] == ['STATUS ' + str(case['status'])], (case, output)
            if case['attributes_usable']:
                output = run(executable, fixture / case['file'], '', 0, 'all', False, ['Name'])
                assert 'PASS' in output and 'V 0 0 ' + 'kept'.encode().hex() in output, (case, output)
            comparisons += 1
        if selected == 'invalid': comparisons += rejection_cases(executable)
    else:
        cases = [case for case in manifest['cases'] if case['name'] == selected]
        assert cases, selected
        for case in cases:
            for layer in case['layers']:
                names = [field['name'] for field in layer['fields']]
                rows = layer['rows']
                ranges = [(0, len(rows)), (len(rows), 0)]
                if selected == 'ordinary':
                    for size in (1, 3): ranges.extend((start, min(size, len(rows) - start)) for start in range(0, len(rows), size))
                geometry = selected != 'collections'
                for first, count in ranges:
                    output = run(executable, fixture / case['file'], layer['name'], first, count, geometry, names)
                    assert 'PASS' in output, (case['name'], layer['name'], first, count, output)
                    metadata = [line.split() for line in output if line.startswith('M ')]
                    actual_fields = [(bytes.fromhex(line[4]).decode(), int(line[2])) for line in metadata]
                    expected_fields = [(field['name'], TYPES[field['type']][0]) for field in layer['fields']] + [('geometry', 9)]
                    assert actual_fields == expected_fields, (actual_fields, expected_fields)
                    values = {(int(line.split(' ', 3)[1]), int(line.split(' ', 3)[2])): line.split(' ', 3)[3]
                              for line in output if line.startswith('V ')}
                    expected = {(column, row): cell(field['type'], data['attributes'][field['name']])
                                for column, field in enumerate(layer['fields']) for row, data in enumerate(rows[first:first + count])}
                    assert values == expected, (case['name'], layer['name'], first, count, values, expected)
                    if geometry:
                        geometries = [line.split()[2] for line in output if line.startswith('G ')]
                        assert len(geometries) == count
                        for row, actual in zip(rows[first:first + count], geometries, strict=True):
                            assert geometry_matches(actual, row['wkb'], manifest['coordinate_absolute_tolerance']), (case['name'], row, actual)
                        measures = [line.split()[2] for line in output if line.startswith('N ')]
                        expected_measures = ['-' if row['consumer']['npoints'] is None else str(row['consumer']['npoints'])
                                             for row in rows[first:first + count]]
                        assert measures == expected_measures, (case['name'], measures, expected_measures)
                    comparisons += count
                if selected == 'collections':
                    output = run(executable, fixture / case['file'], layer['name'], 0, len(rows), True, ['Name'])
                    assert 'STATUS 25' in output, output
                if len(case['layers']) == 1:
                    output = run(executable, fixture / case['file'], '', 0, 'all', False, names)
                    assert 'PASS' in output, output
                else:
                    output = run(executable, fixture / case['file'], '', 0, 'all', False, names)
                    assert 'STATUS 1' in output, output
    for server in SERVERS.values(): server.close()
    assert comparisons or selected == 'layers'
    print(f'PASS KML {selected}: {comparisons} row/status comparisons')


if __name__ == '__main__': main()
