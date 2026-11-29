# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU controls for complete occurrence comparisons and required oracle evidence."""

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from geometry_maps import oracle


class GeometryMapOracle(unittest.TestCase):
    def test_corrupted_expected_row_fails(self):
        rows = oracle.corpus()
        wanted = oracle.expected(rows, [4, 1, 4, 0])
        actual = [dict(row) for row in wanted]
        actual[2]['payload'] += 1
        with self.assertRaises(AssertionError):
            oracle.compare(actual, wanted)
        with self.assertRaises(AssertionError):
            oracle.compare(actual, wanted, ordered=False)
        with self.assertRaises(AssertionError):
            oracle.compare([], wanted)

    def test_area_beyond_twice_the_bound_fails(self):
        import math

        rows = oracle.corpus()
        wanted = oracle.expected(rows, list(range(len(rows))))
        index = next(i for i, row in enumerate(wanted) if isinstance(row['area'], float) and row['area'] > 0)
        actual = [dict(row) for row in wanted]
        actual[index]['area'] = math.nextafter(wanted[index]['area'], math.inf)
        oracle.compare(actual, wanted)
        actual[index]['area'] = wanted[index]['area'] * (1 + 2 ** -20)
        with self.assertRaises(AssertionError):
            oracle.compare(actual, wanted)
        with self.assertRaises(AssertionError):
            oracle.compare(actual, wanted, ordered=False)

    def test_envelope_capture_sources_and_srid_controls(self):
        import copy
        import struct
        import geometry_functions_file_fixture as fixture
        import oracle_manifest

        result = oracle.eager_envelopes()
        record = result['geometry']['polygonal']['4326']
        columns = [column['name'] for column in record['columns']]
        expected = [row[columns.index('sample_envelope')] for row in record['rows']]
        oracle.compare_envelopes(expected, expected, 4326)
        wrong = expected.copy()
        i = next(i for i, value in enumerate(wrong) if value is not None)
        data = bytearray.fromhex(wrong[i])
        struct.pack_into('<I', data, 5, 3857)
        wrong[i] = data.hex()
        with self.assertRaises(AssertionError):
            oracle.compare_envelopes(wrong, expected, 4326)
        wrong = expected.copy()
        data = bytearray.fromhex(wrong[i])
        for offset in range(17, len(data), 16):
            struct.pack_into('<d', data, offset, struct.unpack_from('<d', data, offset)[0] + .125)
        wrong[i] = data.hex()
        with self.assertRaises(AssertionError):
            oracle.compare_envelopes(wrong, expected, 4326)
        changed = copy.deepcopy(result)
        rows = changed['geometry']['polygonal']['4326']['rows']
        column = columns.index('sample')
        rows[0][column], rows[2][column] = rows[2][column], rows[0][column]
        sealed = oracle_manifest.seal(fixture.EAGER_ENVELOPE.parent, changed, names=(),
                                      capture=fixture.eager_envelope_capture_sql())
        original = Path.read_bytes
        with mock.patch.object(Path, 'read_bytes', lambda path: sealed if path == fixture.EAGER_ENVELOPE else original(path)), \
                self.assertRaises(ValueError):
            oracle.eager_envelopes()

    def test_buffer_stored_geometry_and_occurrence_controls(self):
        rows = oracle.buffer_native()
        selected = [next(row for row in rows if row["name"] == name)
                    for name in ("square-in", "holed-in")]
        sources = [row["input_wkb"] for row in selected]
        expected = [row["output_wkb"] for row in selected]
        labels = [8, 8]
        def compare(actual=expected, index=labels, wanted=expected):
            oracle.compare_buffers(actual, wanted, sources, -1., index, labels)
        compare()
        for actual in (expected[::-1], [None, expected[1]], [sources[0], expected[1]], expected[:-1]):
            compare()
            with self.assertRaises(AssertionError):
                compare(actual)
        compare()
        with self.assertRaises(AssertionError):
            compare(index=[8, 3])
        for missing in ([], expected[:-1]):
            compare()
            with self.assertRaises(AssertionError):
                compare(wanted=missing)

    def test_buffer_diagnostics_keep_srid_and_geometry_failures_strict(self):
        import struct

        rows = [row for row in oracle.buffer_native() if row["name"] in ("notch-in", "multipolygon-apart")]
        self.assertEqual(len(rows), 2)
        for row in rows:
            expected = row["output_wkb"]
            source = row["input_wkb"]
            def compare(actual):
                oracle.compare_buffers([actual], [expected], [source], float(row["distance"]), [8], [8])
            compare(expected)
            raw = bytes.fromhex(expected)
            code = struct.unpack_from("<I", raw, 1)[0]
            self.assertEqual(code, 6)
            srid_only = (raw[:1] + struct.pack("<II", code | 0x20000000, 3857) + raw[5:]).hex()
            with self.subTest(case=row["name"], defect="srid"), self.assertRaises(AssertionError) as error:
                compare(srid_only)
            self.assertIn("row 0, index=8", str(error.exception))
            self.assertIn("got 3857, expected 0", str(error.exception))
            changed = bytearray(raw)
            struct.pack_into("<d", changed, 38, struct.unpack_from("<d", changed, 38)[0] + .125)
            compare(expected)
            with self.subTest(case=row["name"], defect="ordinate"), self.assertRaises(AssertionError) as error:
                compare(changed.hex())
            self.assertIn("actual_wkb=" + changed.hex(), str(error.exception))

    def test_retained_ewkb_capture_labels_and_full_geometry(self):
        import hashlib
        import pyarrow as pa
        import struct

        capture = json.loads((oracle.ROOT / "tests/fixtures/buffer-retained-ewkb.json").read_bytes())
        native = {row["name"]: row for row in oracle.buffer_native()}
        self.assertEqual({row["name"] for row in capture["cases"]}, {"notch-in", "multipolygon-apart"})
        for row in capture["cases"]:
            reference = native[row["name"]]
            raw = bytes.fromhex(row["actual_wkb"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])
            self.assertEqual(row["source_srid"], 3857)
            positions = [2, 0, 2, 1, 3]
            labels = [["a", "b", "a", ""][i] for i in positions]
            expected = [None if i == 1 else reference["output_wkb"] for i in positions]
            sources = [None if i == 1 else reference["input_wkb"] for i in positions]
            field = pa.field("0", pa.large_binary(), metadata={b"ARROW:extension:name": b"geoarrow.wkb",
                b"spatial-cudf.geometry-encoding": b"ewkb"})
            table = pa.Table.from_arrays([pa.array([None if i == 1 else raw for i in positions])],
                                        schema=pa.schema([field]))
            actual = oracle.buffer_cells(table)
            def compare(values=actual, index=labels, srid=row["source_srid"],
                        marker=field.metadata.get(b"spatial-cudf.geometry-encoding")):
                oracle.compare_buffers(values, expected, sources, float(reference["distance"]), index, labels,
                                       retained_ewkb_srid=srid if marker == b"ewkb" else None)
            compare()
            with self.subTest(case=row["name"], defect="missing_ewkb_marker"), self.assertRaises(AssertionError):
                compare(marker=None)
            for srid in (0, 4326):
                changed = bytearray(raw)
                struct.pack_into("<I", changed, 5, srid)
                compare()
                with self.subTest(case=row["name"], defect="root_label", srid=srid), self.assertRaises(AssertionError):
                    compare([changed.hex(), *actual[1:]])
            member = raw[:14] + struct.pack("<II", 0x20000003, 4326) + raw[18:]
            with self.subTest(case=row["name"], defect="member_label"), self.assertRaises(AssertionError) as error:
                compare([member.hex(), *actual[1:]])
            self.assertRegex(str(error.exception), r"member=\(\d+,\)")
            self.assertIn("got 4326, expected 3857", str(error.exception))
            changed = bytearray(raw)
            struct.pack_into("<d", changed, 42, struct.unpack_from("<d", changed, 42)[0] + .125)
            with self.subTest(case=row["name"], defect="shape"), self.assertRaises(AssertionError):
                compare([changed.hex(), *actual[1:]])
            wrong_family = bytearray(raw)
            struct.pack_into("<I", wrong_family, 1, 0x20000007)
            with self.subTest(case=row["name"], defect="family"), self.assertRaises(AssertionError):
                compare([wrong_family.hex(), *actual[1:]])
            with self.subTest(case=row["name"], defect="validity"), self.assertRaises(AssertionError):
                compare([None, *actual[1:]])
            with self.subTest(case=row["name"], defect="occurrence"), self.assertRaises(AssertionError):
                compare(index=["wrong", *labels[1:]])
            with self.subTest(case=row["name"], defect="standard_wkb"), self.assertRaises(AssertionError):
                compare(srid=None)
            compare(expected, srid=0)
            zero_root = bytearray(member)
            struct.pack_into("<I", zero_root, 5, 0)
            with self.subTest(case=row["name"], defect="zero_member_label"), self.assertRaises(AssertionError):
                compare([zero_root.hex(), *expected[1:]], srid=0)
            with self.subTest(case=row["name"], defect="zero_label"), self.assertRaises(AssertionError):
                compare(srid=0)

    def test_buffer_missing_or_tampered_presentation_fails(self):
        oracle.buffer_presentation()
        original = Path.read_bytes
        for defect in ("missing", "empty"):
            def corrupted(path):
                data = original(path)
                if path.name != "eager-buffer.json":
                    return data
                if defect == "missing":
                    raise FileNotFoundError(path)
                record = json.loads(data)
                record["cases"] = []
                return json.dumps(record).encode()
            oracle.buffer_presentation()
            with self.subTest(defect=defect), mock.patch.object(Path, "read_bytes", corrupted),                     self.assertRaises((ValueError, FileNotFoundError)):
                oracle.buffer_presentation()

    def test_buffer_entrypoint_verifies_without_reference_consumers(self):
        import contextlib
        import io
        import geometry_functions_file_fixture as fixture

        before = fixture.BUFFER_PRESENTATION.read_bytes()
        with mock.patch.dict(sys.modules, {"geopandas": None, "shapely": None}):
            with mock.patch.object(sys, "argv", [fixture.__file__, "eager-buffer-check"]):
                fixture.main()
            with mock.patch.object(sys, "argv", [fixture.__file__, "eager-buffer-generate"]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                fixture.main()
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(fixture.BUFFER_PRESENTATION.read_bytes(), before)

    def buffer_option_observation(self, case, options):
        from geometry_functions_file_fixture import eager_buffer_arguments

        arguments = dict(resolution=16, cap_style="round", join_style="round", mitre_limit=5., single_sided=False)
        arguments.update(eager_buffer_arguments(options[case["option"]]))
        arguments.pop("distance", None)
        actual = None
        gaps = []
        try:
            _, gaps = self.buffer_options(**arguments)
        except (TypeError, ValueError, OverflowError) as error:
            actual = type(error).__name__
        self.assertEqual(actual, case.get("error"))
        if actual is None:
            self.assertEqual(bool(gaps), case["option"] in {
                "resolution_float", "resolution_text", "single_integer", "single_fraction", "single_text", "cap_flat_fraction", "cap_zero",
                "q_float", "q_text", "flat", "bevel", "single", "mitre_nan", "q_large", "q_numpy_overflow"})

    def test_buffer_scalar_options_match_stored_reference_categories(self):
        import importlib.util
        from geometry_functions_file_fixture import eager_buffer_argument_fixture, eager_buffer_fixture

        spec = importlib.util.spec_from_file_location("eager_buffer_options", oracle.ROOT / "python/cugeo/geometry/_eager.py")
        eager = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eager)
        self.buffer_options = eager._buffer_options
        record = eager_buffer_argument_fixture()
        options = dict(record["options"])
        for case in record["cases"]:
            with self.subTest(option=case["option"], crs=case["crs"], selection=case["selection"]):
                self.buffer_option_observation(case, options)
        original = eager_buffer_fixture()
        options.update({name: raw for raw, name in original["options"]})
        for case in original["cases"]:
            if case["profile"] == "points" and case["selection"] == "all" and case["crs"] is None and (
                    case["option"].startswith("q") or case["option"] in {"flat", "bevel", "single", "mitre_none", "mitre_zero", "mitre_nan", "bad_cap", "bad_join"}):
                with self.subTest(original_option=case["option"]):
                    self.buffer_option_observation(case, options)
        baseline = next(case for case in record["cases"] if case["option"] == "resolution_list")
        self.buffer_option_observation(baseline, options)
        with self.assertRaises(AssertionError):
            self.buffer_option_observation({**baseline, "error": "ValueError"}, options)

    def test_buffer_supplement_requires_complete_unchanged_evidence(self):
        import geometry_functions_file_fixture as fixture
        import oracle_manifest

        fixture.eager_buffer_argument_fixture()
        path = fixture.ROOT / "tests/fixtures/eager-buffer-arguments.json"
        original = Path.read_bytes
        data = original(path)
        for defect in ("missing", "incomplete", "identity"):
            def corrupted(current):
                if current != path:
                    return original(current)
                if defect == "missing":
                    raise FileNotFoundError(path)
                record = json.loads(data)
                if defect == "incomplete":
                    record["cases"].pop()
                else:
                    record["reference"]["geopandas"] = "0.0"
                return oracle_manifest.encode(record)
            fixture.eager_buffer_argument_fixture()
            with self.subTest(defect=defect), mock.patch.object(Path, "read_bytes", corrupted), \
                    self.assertRaises((ValueError, FileNotFoundError)):
                fixture.eager_buffer_argument_fixture()

    def test_arrow_snapshot_preserves_nan_payloads_validity_and_metadata(self):
        import copy
        import pyarrow as pa
        import struct

        empty = next(case for case in oracle.buffer_native() if case["name"] == "point-empty")
        x, y = struct.unpack("<dd", bytes.fromhex(empty["input_wkb"])[5:])
        field = pa.field("geometry", pa.struct([("x", pa.float64()), ("y", pa.float64())]),
                         metadata={b"ARROW:extension:name": b"geoarrow.point"})
        schema = pa.schema([field, pa.field("occurrence", pa.int64()), pa.field("bytes", pa.binary())],
                           metadata={b"index": b"occurrence"})
        rows = [{"geometry": {"x": x, "y": y}, "occurrence": 8, "bytes": b"a"},
                {"geometry": {"x": 0., "y": 1.}, "occurrence": 8, "bytes": b"b"},
                {"geometry": None, "occurrence": 3, "bytes": None}]
        before = pa.Table.from_pylist(rows, schema=schema)
        self.assertFalse(before.equals(before, check_metadata=True))
        oracle.compare_arrow(before, before)
        oracle.compare_arrow(pa.Table.from_pylist(rows, schema=schema), before)
        for defect in ("payload", "validity", "occurrence", "bytes", "zero", "row"):
            changed = copy.deepcopy(rows)
            if defect == "payload":
                changed[0]["geometry"]["x"] = struct.unpack("<d", bytes.fromhex("010000000000f87f"))[0]
            elif defect == "validity":
                changed[0]["geometry"] = None
            elif defect == "occurrence":
                changed[0], changed[1] = changed[1], changed[0]
            elif defect == "bytes":
                changed[1]["bytes"] = b"c"
            elif defect == "zero":
                changed[1]["geometry"]["x"] = -0.
            else:
                changed.pop()
            oracle.compare_arrow(before, before)
            with self.subTest(defect=defect), self.assertRaises(AssertionError):
                oracle.compare_arrow(pa.Table.from_pylist(changed, schema=schema), before)
        with self.assertRaises(AssertionError):
            oracle.compare_arrow(before.replace_schema_metadata({b"index": b"other"}), before)
        children = [pa.array([x, 0., 100.]), pa.array([y, 1., 200.])]
        hidden = pa.StructArray.from_arrays(children, fields=list(field.type), mask=pa.array([False, False, True]))
        oracle.compare_arrow(before.set_column(0, field, hidden), before)


    def test_missing_oracle_fails(self):
        original = Path.read_bytes

        def missing(path):
            if path.name == 'point-polygon-neq.tsv':
                raise FileNotFoundError(path)
            return original(path)

        with mock.patch.object(Path, 'read_bytes', missing), self.assertRaises(FileNotFoundError):
            oracle.corpus()

    def test_changed_evidence_meaning_fails(self):
        checked = oracle.checked

        def altered(directory, name, manifest):
            raw = checked(directory, name, manifest)
            if name == 'measures.tsv':
                raw = raw.replace(b'13\t0\tST_Polygon', b'13\t0\tST_Point')
            return raw

        with mock.patch.object(oracle, 'checked', altered), self.assertRaises(ValueError):
            oracle.corpus()

    def test_missing_eager_reference_fails(self):
        original = Path.read_bytes

        def missing(path):
            if path.name == 'eager-query.json':
                raise FileNotFoundError(path)
            return original(path)

        with mock.patch.object(Path, 'read_bytes', missing), self.assertRaises(FileNotFoundError):
            oracle.eager()
        for polygonal in (False, True):
            with mock.patch.object(Path, 'read_bytes', missing), self.assertRaises(FileNotFoundError):
                oracle.eager_measures(polygonal=polygonal)

    def test_partial_or_repeated_eager_scalar_captures_fail(self):
        cases = oracle.eager()
        original = Path.read_bytes
        capture = json.loads((oracle.ROOT / "tests/fixtures/eager-query.json").read_bytes())
        variants = [cases[:i] + cases[i + 1:] for i in range(len(cases))]
        variants += [cases + cases[:1], list(reversed(cases))]
        for changed in variants:
            def incomplete(path):
                if path.name == "eager-query.json":
                    return json.dumps({**capture, "cases": changed}).encode()
                return original(path)
            with self.subTest(scalars=[case["scalar"] for case in changed]), \
                    mock.patch.object(Path, "read_bytes", incomplete), self.assertRaises(ValueError):
                oracle.eager()

    def test_polygonal_reference_is_required_and_complete(self):
        original = Path.read_bytes
        capture = json.loads((oracle.ROOT / "tests/fixtures/eager-query.json").read_bytes())
        for cases in ([], capture["polygonal_cases"][:-1], capture["polygonal_cases"] * 2):
            def changed(path):
                if path.name == "eager-query.json":
                    return json.dumps({**capture, "polygonal_cases": cases}).encode()
                return original(path)
            with self.subTest(cases=len(cases)), mock.patch.object(Path, "read_bytes", changed), \
                    self.assertRaises(ValueError):
                oracle.eager(polygonal=True)

    def test_eager_file_inputs_require_unchanged_capture_and_complete_files(self):
        import geometry_functions_file_fixture as fixture
        from oracle_manifest import StoredOracleError

        fixture.eager_files_fixture(check=True)
        original = Path.read_bytes
        for name in ("polygonal.parquet", "eager-query.json"):
            def corrupted(path):
                raw = original(path)
                return raw + b" " if path.name == name else raw
            with self.subTest(name=name), mock.patch.object(Path, "read_bytes", corrupted), \
                    self.assertRaises((StoredOracleError, ValueError)):
                fixture.eager_files_fixture(check=True)
        def missing(path):
            if path.name == "points.geojson":
                raise FileNotFoundError(path)
            return original(path)
        with mock.patch.object(Path, "read_bytes", missing), self.assertRaises((StoredOracleError, FileNotFoundError)):
            fixture.eager_files_fixture(check=True)

    def test_arrow_join_requires_exact_inputs_and_stored_answers(self):
        import copy
        import pandas as pd
        import pyarrow.parquet as pq
        from geometry_maps import sjoin

        tables = [pq.read_table(sjoin.PAIRS / f'eager-{family}.parquet').drop(['bin'])
                  for family in ('point', 'polygon')]
        indices = [pd.Index([2**53 + 1 + i % 3 for i in range(len(t))], name=name)
                   for t, name in zip(tables, ('L', 'R'))]
        positions = [t['position'].to_pylist() for t in tables]
        for how in ('inner', 'left'):
            table, index, pairs = sjoin.arrow_expected(tables, indices, ('point', 'polygon'), positions, how)
            self.assertTrue(pairs)
            self.assertEqual(index.tolist(), [indices[0][i] for i, _ in pairs])
            manifest = json.loads((sjoin.PAIRS / 'manifest.json').read_text())
            lines = oracle.checked(sjoin.PAIRS, f'eager-point-polygon-{how}.tsv', manifest).decode().splitlines()
            self.assertEqual(list(zip(table['position_left'].to_pylist(), table['position_right'].to_pylist())),
                             [(positions[0][i], None if j is None else positions[1][j]) for i, j in pairs])
            from collections import Counter
            self.assertEqual(Counter(pairs), Counter(tuple(None if v == r'\N' else int(v)
                for v in line.split('\t')[:2]) for line in lines))
            observed = sjoin.observations()
            for changed in ({**observed, 'cases': {}}, {**observed, 'descriptors': []}):
                with mock.patch.object(sjoin, 'observations', return_value=changed), \
                        self.assertRaises((KeyError, IndexError)):
                    sjoin.arrow_expected(tables, indices, ('point', 'polygon'), positions, how)
            with mock.patch.object(sjoin, 'DIRECTORY', Path('/missing-crossing-expectations')), \
                    self.assertRaises(FileNotFoundError):
                sjoin.arrow_expected(tables, indices, ('point', 'polygon'), positions, how)
            original = Path.read_bytes
            def corrupted(path):
                raw = original(path)
                return raw + b' ' if path.name == 'containers.json' else raw
            with mock.patch.object(Path, 'read_bytes', corrupted), self.assertRaises(ValueError):
                sjoin.arrow_expected(tables, indices, ('point', 'polygon'), positions, how)
            wrong_positions = copy.deepcopy(positions)
            wrong_positions[0][0] = wrong_positions[0][1]
            with self.assertRaises(ValueError):
                sjoin.arrow_expected(tables, indices, ('point', 'polygon'), wrong_positions, how)
