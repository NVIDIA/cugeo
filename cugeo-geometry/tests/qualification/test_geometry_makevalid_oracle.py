# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier MakeValid capture identity and exact WKB comparison controls."""
import contextlib
import copy
import csv
import fractions
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("makevalid_oracle", ROOT / "tools/geometry_makevalid_oracle.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


BATCH_SPEC = importlib.util.spec_from_file_location(
    "buffer_comparison", ROOT / "crates/execution/tests/support/buffer_geometry_comparison.py")
BATCH = importlib.util.module_from_spec(BATCH_SPEC)
BATCH_SPEC.loader.exec_module(BATCH)
WKB_SPEC = importlib.util.spec_from_file_location("host_wkb", ROOT / "tools/wkb_emptiness_file_fixture.py")
WKB = importlib.util.module_from_spec(WKB_SPEC)
WKB_SPEC.loader.exec_module(WKB)


class MakeValidOracle(unittest.TestCase):
    def test_capture_identity_and_reference_controls(self):
        rows = TOOL.check_offline()
        for row in rows:
            if row["sqlstate"] != "00000":
                self.assertIsInstance(row["message"], str)
                self.assertTrue(row["message"].strip())
            if row["sqlstate"] != "00000" or row["output"] is None:
                continue
            expected = TOOL.canonical(TOOL.decode(row["output"]))
            for control in row["controls"]:
                if control["name"] == "translated" and not row["empty"]:
                    self.assertFalse(control["topology_equal"], row["name"])
                    self.assertNotEqual(expected, TOOL.canonical(TOOL.decode(control["wkb"])))
        captured = {row["name"]: row for row in rows}
        for name, control_name in (("inward_spike", "areal"), ("empty_member", "areal"),
                                   ("collapsed_line", "reverse"), ("collapsed_point", "collection"),
                                   ("xyz", "xy")):
            with self.subTest(name=name, control=control_name):
                row = captured[name]
                control = next(c for c in row["controls"] if c["name"] == control_name)
                self.assertTrue(control["topology_equal"])
                self.assertNotEqual(TOOL.canonical(TOOL.decode(row["output"])),
                                    TOOL.canonical(TOOL.decode(control["wkb"])))

    def test_capture_rejects_missing_rows_and_modified_bytes(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch) / "capture"
            shutil.copytree(TOOL.FIXTURE, directory)
            path = directory / "cases.json"
            path.write_text("[]\n")
            with self.assertRaises(ValueError):
                TOOL.check_offline(directory)
            original = {name: (TOOL.FIXTURE / name).read_bytes()
                        for name in ("capture.sql", "cases.json", "manifest.json")}
            baseline = json.loads(original["cases.json"])

            def write(rows, manifest):
                path.write_text(json.dumps(rows))
                manifest["sha256"]["cases.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
                (directory / "manifest.json").write_text(json.dumps(manifest))

            for fault in ("inventory", "sql", "build", "generator", "reference", "control",
                          "missing_message", "empty_message", "blank_message", "number_message"):
                with self.subTest(fault=fault):
                    rows = copy.deepcopy(baseline)
                    manifest = json.loads(original["manifest.json"])
                    if fault == "inventory":
                        rows = [row for row in rows if row["name"] != "inward_spike"]
                    elif fault == "sql":
                        sql = (directory / "capture.sql").read_bytes().replace(b"ST_MakeValid(a)", b"ST_Buffer(a,0)")
                        (directory / "capture.sql").write_bytes(sql)
                        manifest["sha256"]["capture.sql"] = hashlib.sha256(sql).hexdigest()
                    elif fault == "build":
                        manifest["reference"]["build"] = "postgis/postgis:latest"
                    elif fault == "generator":
                        manifest["sources"] = {"tools/geometry_makevalid_oracle.py": "0" * 64}
                    elif fault == "reference":
                        manifest["reference"]["postgis"] = "3.6.4 0123456"
                    elif fault == "control":
                        next(row for row in rows if row["name"] == "bowtie")["controls"][0]["wkb"] = "01"
                    else:
                        error = next(row for row in rows if row["sqlstate"] != "00000")
                        error.pop("message", None)
                        if fault != "missing_message":
                            error["message"] = {"empty_message": "", "blank_message": " \t", "number_message": 1}[fault]
                    write(rows, manifest)
                    expected = {"sql": "rendered files: capture.sql differs from the generator",
                                "build": "reference identity: build", "generator": "rendered files: manifest.json fields differ from the generator",
                                "reference": "reference identity: the capture differs from the pin"}.get(fault)
                    with self.assertRaises(struct.error if fault == "control" else ValueError) as raised:
                        TOOL.check_offline(directory)
                    if expected:
                        self.assertIn(expected, str(raised.exception))
                    for name, payload in original.items():
                        (directory / name).write_bytes(payload)
                    self.assertEqual(TOOL.check_offline(directory), baseline)

    def test_comparison_accepts_rotation_and_sibling_order_only(self):
        # Independent SQL oracle polygons also exercise the repair comparison contract.
        path = ROOT / "backends/cuda/tests/geometry/fixtures/geometry-overlay-oracle.tsv"
        with path.open() as source:
            rows = [r for r in csv.DictReader(source, delimiter="\t")
                    if r["outcome"] == "ok" and r["polygonal_wkb"]]
        self.assertTrue(rows)
        for row in rows:
            tree = TOOL.decode(row["polygonal_wkb"])
            changed = copy.deepcopy(tree)
            def rotate(node):
                if node[0] == 3:
                    node[3] = [r[1:-1] + r[:2] if r else r for r in node[3]]
                    node[3][1:] = reversed(node[3][1:])
                elif node[0] >= 4:
                    node[3].reverse()
                    for child in node[3]:
                        rotate(child)
            rotate(changed)
            self.assertEqual(TOOL.canonical(tree), TOOL.canonical(changed), row["name"])
            changed[2] += 1
            self.assertNotEqual(TOOL.canonical(tree), TOOL.canonical(changed))
        tree = TOOL.decode(rows[0]["polygonal_wkb"])
        for mutation in ("orientation", "coordinate", "dimension", "type", "nesting"):
            changed = copy.deepcopy(tree)
            if mutation == "orientation":
                changed[3][0].reverse()
            elif mutation == "coordinate":
                changed[3][0][1][0] = struct.pack(">d", 123.5).hex()
            elif mutation == "dimension":
                changed[1] = 1
            elif mutation == "type":
                changed = [6, tree[1], tree[2], [changed]]
            else:
                changed = [7, tree[1], tree[2], [[7, tree[1], tree[2], [changed]]]]
            self.assertNotEqual(TOOL.canonical(tree), TOOL.canonical(changed), mutation)
        captured = {row["name"]: TOOL.decode(row.get("output")) for row in TOOL.check_offline()}
        for name, mutation in (("inward_spike", "drop_line"), ("collapsed_line", "line_direction"),
                               ("valid_hole", "shell"), ("nested_transport", "flatten"),
                               ("empty_member", "drop_empty"), ("nested_result", "duplicate")):
            with self.subTest(name=name, mutation=mutation):
                tree = captured[name]
                changed = copy.deepcopy(tree)
                if mutation == "drop_line":
                    changed[3] = [child for child in changed[3] if child[0] != 2]
                elif mutation == "line_direction":
                    for line in changed[3]:
                        line[3].reverse()
                elif mutation == "shell":
                    changed[3][0], changed[3][1] = changed[3][1], changed[3][0]
                elif mutation == "flatten":
                    changed[3] = changed[3][0][3] + changed[3][1:]
                elif mutation == "drop_empty":
                    changed[3] = [child for child in changed[3] if child[3]]
                else:
                    lines = next(child for child in changed[3] if child[0] == 5)[3]
                    lines.append(copy.deepcopy(lines[0]))
                self.assertNotEqual(TOOL.canonical(tree), TOOL.canonical(changed), mutation)

    def test_check_runs_offline(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(sys, "argv", ["tool", "check"]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(TOOL.main(), 0)

    def compare_buffer(self, actual, expected, source, distance):
        """One full row: the key, a Buffer cell at `distance` and an exact NULL cell."""
        batch = {"actual": [["key", actual, r"\N"]], "expected": [["key", expected, r"\N"]],
                 "table": "t", "column": "geom", "distances": [None, distance, None], "areas": [None] * 3,
                 "ordered": False}
        return BATCH.compare_batches([batch], lambda table, column: {"key": BATCH.geometry(source)})[0]

    def test_buffer_batch_keeps_structure_exact_and_coordinates_within_tau(self):
        # The source is a Point at the origin, so tau = 2^-46 max(0, 0.5) = 2^-47.
        tau = math.ldexp(0.5, -46)
        shell = WKB.square(0, 0, 4, 4)
        hole = WKB.square(1, 1, 2, 2)
        rings = [shell, hole]
        polygon = WKB.polygon(rings)
        second = WKB.polygon([WKB.square(10, 10, 11, 11)])
        baseline = WKB.multi(6, [polygon, second])
        rotated = [ring[1:-1] + ring[:2] for ring in rings]
        reordered = WKB.multi(6, [second, WKB.polygon(rotated)])
        def moved(delta):
            changed = copy.deepcopy(rings)
            changed[0][1] = (4 + delta, 0)
            return WKB.multi(6, [WKB.polygon(changed), second])
        srid = lambda value: struct.pack("<BII", 1, 0x20000006, value) + baseline[5:]
        controls = [
            (baseline, reordered, True),
            (None, None, True),
            (baseline, moved(tau / 2), True),
            (baseline, moved(2 * tau), False),
            (baseline, WKB.multi(6, [WKB.polygon([shell[::-1], hole]), second]), False),
            (baseline, WKB.multi(6, [WKB.polygon([hole, shell]), second]), False),
            (baseline, WKB.multi(6, [polygon, second, second]), False),
            (baseline, WKB.multi(7, [polygon, second]), False),
            (polygon, WKB.polygon(rings, dim="z"), False),
            (srid(4326), srid(3857), False),
            (baseline, WKB.multi(6, [WKB.polygon([shell]),
                                     WKB.polygon([WKB.square(10, 10, 11, 11), hole])]), False),
            (baseline, None, False),
            (WKB.point((0.0, 0.0)), WKB.point((-0.0, 0.0)), False),
        ]
        cell = lambda geometry: r"\N" if geometry is None else geometry.hex()
        for actual, expected, equal in controls:
            with self.subTest(actual=cell(actual), expected=cell(expected)):
                self.assertEqual(self.compare_buffer(cell(actual), cell(expected), WKB.point((0, 0)).hex(), 0.5),
                                 equal)

    def test_buffer_batch_rejects_missing_or_malformed_pairs(self):
        point = WKB.point((0, 0)).hex()
        for cell in (None, 1, "not hex", point + "00", "0103000000"):
            with self.subTest(cell=cell):
                with self.assertRaises((ValueError, struct.error)):
                    BATCH.geometry(cell)
        inputs = lambda table, column: {"key": BATCH.geometry(point)}
        row = {"actual": [["key", point]], "expected": [["key", point]], "table": "t", "column": "geom",
               "distances": [None, 1.0], "areas": [None, None], "ordered": False}
        malformed = [
            [],
            [{}],
            [dict(row, actual=[["key", point, point]])],
            [dict(row, actual=[["other", point]])],
            [dict(row, distances=[None, None])],
            [dict(row, distances=[None, float("nan")])],
            [dict(row, distances=[None, None], areas=[None, float("nan")])],
            [dict(row, areas=[None, 1.0])],
            [dict(row, areas=[None])],
            [dict(row, distances=[None, 1.0, None])],
            [{key: value for key, value in row.items() if key != "areas"}],
            [dict(row, ordered=1)],
        ]
        for batches in malformed:
            with self.subTest(batches=batches):
                with self.assertRaises((ValueError, KeyError)):
                    BATCH.compare_batches(batches, inputs)

    def reference_row(self, name):
        """A row of the BUFFER oracle (captured ST_Buffer, through its generator): (input, output, distance)."""
        fixture = ROOT / "backends/cuda/tests/geometry/fixtures/buffer-oracle.tsv"
        csv.field_size_limit(1 << 30)
        with fixture.open(newline="") as rows:
            row = next(r for r in csv.DictReader(rows, delimiter="\t") if r["name"] == name)
        return row["input_wkb"], row["output_wkb"], float(row["distance"])

    def with_shell(self, output, change):
        """The polygon `output` with its shell's vertices (open, as read) replaced by change(vertices)."""
        vertices = list(map(BATCH.point, TOOL.canonical(TOOL.decode(output))[3][0]))
        shell = change(vertices)
        return WKB.polygon([shell + shell[:1]]).hex()

    def test_buffer_ring_traversal_and_counts_by_row_class(self):
        # point: a Point at distance 1, whose vertex counts are exact; utm-tiny-out: a square at UTM magnitude
        # buffered by 1e-6, resolution-limited (1e-4 |d| < 2^-40 S), whose counts may differ.
        def swapped(v):
            v[1], v[2] = v[2], v[1]
            return v
        def moved(delta):
            def change(v):
                (px, py), (x, y), (nx, ny) = v[-1], v[0], v[1]
                length = math.hypot(nx - px, ny - py)
                return [(x - (ny - py) / length * delta, y + (nx - px) / length * delta)] + v[1:]
            return change
        def closing_midpoint(off):
            def change(v):
                (ax, ay), (bx, by) = v[-1], v[0]
                return v + [((ax + bx) / 2 + off, (ay + by) / 2 + off)]
            return change
        def behind(back, aside):
            # The midpoint of the longest edge, then a vertex `back` behind it along the edge and `aside` to its left,
            # the ring staying simple.
            def change(v):
                k = max(range(len(v)), key=lambda i: math.dist(v[i], v[i - 1]))
                (px, py), (x, y) = v[k - 1], v[k]
                ux, uy = (x - px) / math.dist(v[k], v[k - 1]), (y - py) / math.dist(v[k], v[k - 1])
                mx, my = (px + x) / 2, (py + y) / 2
                return v[:k] + [(mx, my), (mx - ux * back - uy * aside, my - uy * back + ux * aside)] + v[k:]
            return change
        for name, limited in (("point", False), ("utm-tiny-out", True)):
            source, output, distance = self.reference_row(name)
            scale = max(abs(v) for v in BATCH.coordinates(BATCH.geometry(source))[0])
            tau = math.ldexp(max(scale, abs(distance)), -46)
            self.assertEqual(1e-4 * abs(distance) < math.ldexp(scale, -40), limited)
            controls = [
                ("same", lambda v: v, True),
                ("another start", lambda v: v[5:] + v[:5], True),
                ("a vertex moved off the boundary by tau / 2", moved(tau / 2), True),
                ("a vertex moved off the boundary by 2 tau", moved(2 * tau), False),
                ("reversed", lambda v: v[::-1], False),
                ("two vertices swapped, the ring crossing itself", swapped, False),
                ("a vertex on the closing edge", closing_midpoint(0.0), limited),
                ("a vertex 4 tau off the closing edge", closing_midpoint(4 * tau), False),
                ("a vertex tau / 2 back along the ring", behind(tau / 2, tau / 2), limited),
                ("a vertex 4 tau back along the ring", behind(4 * tau, tau / 2), False),
            ]
            for label, change, equal in controls:
                with self.subTest(row=name, control=label):
                    actual = self.with_shell(output, change)
                    self.assertEqual(self.compare_buffer(actual, output, source, distance), equal)

    def test_buffer_crossed_square_fails_although_every_vertex_is_on_the_boundary(self):
        square = [(0, 0), (2, 0), (4, 0), (4, 2), (4, 4), (2, 4), (0, 4), (0, 2)]
        crossed = [square[0], square[3], square[2], square[1]] + square[4:]
        def area(ring):
            return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1])) / 2
        self.assertGreater(area(crossed), 0, "the crossed ring keeps the square's direction")
        expected = WKB.polygon([square + square[:1]]).hex()
        source = WKB.polygon([WKB.square(1, 1, 3, 3)]).hex()
        self.assertTrue(self.compare_buffer(expected, expected, source, 1.0))
        self.assertFalse(self.compare_buffer(WKB.polygon([crossed + crossed[:1]]).hex(), expected, source, 1.0))

    def test_buffer_rings_that_cross_fail_although_they_follow_within_tau(self):
        # d = 0 and S = 4, so tau = 2^-44; vertices 2^-48 apart lie within tau of each other's position, and a swap
        # steps back less than 2 tau. Each tangled ring keeps the expected direction and vertex count.
        h = math.ldexp(1.0, -48)
        def sign(o, a, b):
            o, a, b = [tuple(map(fractions.Fraction, p)) for p in (o, a, b)]
            cross = (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
            return (cross > 0) - (cross < 0)
        def cross(a, b, c, d):
            return sign(a, b, c) * sign(a, b, d) < 0 and sign(c, d, a) * sign(c, d, b) < 0
        def polygon(*rings):
            return WKB.polygon([ring + ring[:1] for ring in rings]).hex()
        shell = [(0.0, 0.0), (2.0, h), (2.0 + h, h), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        swapped = [shell[0], shell[2], shell[1]] + shell[3:]
        self.assertTrue(cross(swapped[0], swapped[1], swapped[2], swapped[3]),
                        "the swap's first edge crosses its third")
        notch = [(0.0, 0.0), (0.0, 4.0), (4.0, 4.0), (4.0, 3.0), (h, 2.0), (4.0, 1.0), (4.0, 0.0)]
        touching = notch[:4] + [(0.0, 2.0)] + notch[5:]
        self.assertEqual(sign(notch[0], notch[1], touching[4]), 0, "the moved notch tip lies on the first edge")
        square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        hole = [(1.0, 1.0), (2.0, h), (3.0, 1.0)]
        through = [hole[0], (2.0, -h), hole[2]]
        self.assertTrue(cross(through[0], through[1], square[0], square[1]), "the moved hole crosses the shell")
        source = polygon(shell)
        controls = [
            ("same", polygon(shell), polygon(shell), True),
            ("a vertex moved by h, the ring still simple", polygon(shell),
             polygon([shell[0], (2.0, 2 * h)] + shell[2:]), True),
            ("two vertices swapped, the ring crossing itself", polygon(shell), polygon(swapped), False),
            ("the notch tip moved by h away from its edge", polygon(notch),
             polygon(notch[:4] + [(2 * h, 2.0)] + notch[5:]), True),
            ("the notch tip moved by h onto an edge, the ring touching itself", polygon(notch), polygon(touching),
             False),
            ("a hole vertex moved by h, inside the shell", polygon(square, hole),
             polygon(square, [hole[0], (2.0, 2 * h), hole[2]]), True),
            ("a hole vertex moved by 2 h, across the shell", polygon(square, hole), polygon(square, through), False),
        ]
        for label, expected, actual, equal in controls:
            with self.subTest(control=label):
                self.assertEqual(self.compare_buffer(actual, expected, source, 0.0), equal)

    def test_buffer_rings_that_cross_at_vertices_fail_and_rings_that_touch_pass(self):
        # d = 0 and S = 4, so tau = 2^-44 and moves of a few h = 2^-48 keep every vertex within tau. The tent's bottom
        # turns at (2 - h, 0) and (2 + h, 0), left as given and right reversed; the square's runs straight there.
        h = math.ldexp(1.0, -48)
        def polygon(*rings):
            return WKB.polygon([ring + ring[:1] for ring in rings])
        square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        tent = [(0.0, -1.0), (2.0 - h, 0.0), (2.0 + h, 0.0), (4.0, -1.0), (4.0, 4.0), (0.0, 4.0)]
        inside = [(1.0, 1.0), (2.0 - h, 2 * h), (2.0, h), (2.0 + h, 2 * h), (3.0, 1.0)]
        dip = [(1.0, 1.0), (2.0 - h, 0.0), (2.0, -h), (2.0 + h, 0.0), (3.0, 1.0)]
        tongue = [(0.0, 0.0), (0.0, 4.0), (4.0, 4.0), (4.0, 3.0), (2 * h, 2.0 + h), (h, 2.0), (2 * h, 2.0 - h),
                  (4.0, 1.0), (4.0, 0.0)]
        controls = [
            ("a hole crossing the shell through vertices inside its edge", polygon(square, inside),
             polygon(square, dip), False),
            ("a hole crossing the shell through vertices where it turns left", polygon(tent, inside),
             polygon(tent, dip), False),
            ("a hole crossing the shell through vertices where it turns right", polygon(tent[::-1], inside),
             polygon(tent[::-1], dip), False),
            ("a hole sharing a segment of the shell",
             polygon(square, [(1.0, 1.0), (2.0 - h, h), (2.0 + h, h), (3.0, 1.0)]),
             polygon(square, [(1.0, 1.0), (2.0 - h, 0.0), (2.0 + h, 0.0), (3.0, 1.0)]), False),
            ("a ring crossing itself through its own vertices", polygon(tongue),
             polygon(tongue[:4] + [(0.0, 2.0 + h), (-h, 2.0), (0.0, 2.0 - h)] + tongue[7:]), False),
            ("a hole of three vertices on a line", polygon(square, [(1.0, 1.0), (2.0, 1.0 + h), (3.0, 1.0)]),
             polygon(square, [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]), False),
            ("a hole collapsed to a point", polygon(square, [(2.0, 2.0), (2.0, 2.0 + h), (2.0 + h, 2.0)]),
             polygon(square, [(2.0, 2.0)] * 3), False),
            ("a hole touching the shell inside its edge", polygon(square, [(1.0, 1.0), (2.0, h), (3.0, 1.0)]),
             polygon(square, [(1.0, 1.0), (2.0, 0.0), (3.0, 1.0)]), True),
            ("a hole touching the shell at a vertex where it turns left",
             polygon(tent, [(1.0, 1.0), (2.0 - h, h), (3.0, 1.0)]),
             polygon(tent, [(1.0, 1.0), (2.0 - h, 0.0), (3.0, 1.0)]), True),
            ("a hole touching the shell at a vertex where it turns right",
             polygon(tent[::-1], [(1.0, 1.0), (2.0 - h, h), (3.0, 1.0)]),
             polygon(tent[::-1], [(1.0, 1.0), (2.0 - h, 0.0), (3.0, 1.0)]), True),
            ("two polygons touching at a corner",
             WKB.multi(6, [polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]),
                           polygon([(2.0 + h, 2.0 + h), (4.0, 2.0 + h), (4.0, 4.0), (2.0 + h, 4.0)])]),
             WKB.multi(6, [polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]),
                           polygon([(2.0, 2.0), (4.0, 2.0), (4.0, 4.0), (2.0, 4.0)])]), True),
            ("two polygons touching where each turns",
             WKB.multi(6, [polygon([(2.0, 2.0), (1.0, 3.0), (1.0, 1.0)]),
                           polygon([(2.0 + h, 2.0), (3.0, 0.0), (4.0, 1.0)])]),
             WKB.multi(6, [polygon([(2.0, 2.0), (1.0, 3.0), (1.0, 1.0)]),
                           polygon([(2.0, 2.0), (3.0, 0.0), (4.0, 1.0)])]), True),
            ("a shell with a repeated vertex", polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]),
             polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 0.0), (4.0, 4.0), (h, 4.0)]), True),
            ("two polygons crossing through vertices",
             WKB.multi(6, [polygon(square), polygon([(1.0, -1.0), (2.0 - h, -2 * h), (2.0, -h), (2.0 + h, -2 * h),
                                                     (3.0, -1.0)])]),
             WKB.multi(6, [polygon(square), polygon([(1.0, -1.0), (2.0 - h, 0.0), (2.0, h), (2.0 + h, 0.0),
                                                     (3.0, -1.0)])]), False),
            ("two polygons sharing a segment",
             WKB.multi(6, [polygon(square[:1] + square[:0:-1]),
                           polygon([(1.0, -1.0), (2.0 - h, -h), (2.0 + h, -h), (3.0, -1.0)])]),
             WKB.multi(6, [polygon(square[:1] + square[:0:-1]),
                           polygon([(1.0, -1.0), (2.0 - h, 0.0), (2.0 + h, 0.0), (3.0, -1.0)])]), False),
        ]
        for label, expected, actual, equal in controls:
            with self.subTest(control=label):
                self.assertEqual(self.compare_buffer(actual.hex(), expected.hex(), polygon(square).hex(), 0.0), equal)

    def test_buffer_holes_out_of_place_or_splitting_the_interior_fail_and_one_touch_passes(self):
        # d = 0 and S = 4, so tau = 2^-44 and moves of a few h = 2^-48 keep every vertex within tau.
        h = math.ldexp(1.0, -48)
        def polygon(*rings):
            return WKB.polygon([ring + ring[:1] for ring in rings])
        square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        diamond = [(2.0, 4.0 - h), (h, 2.0), (2.0, h), (4.0 - h, 2.0)]
        tiny = [(2.0 - h, h), (2.0 + h, h), (2.0, 2 * h)]
        frame = [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]
        left = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
        hook = [(2.0, 0.0), (4.0, -1.0), (4.0, 3.0), (2.0, 2.0), (3.0, 1.0)]
        left_holes = [[(2.0, 0.0), (1.0, 0.5), (1.5, 1.0)], [(2.0, 2.0), (1.5, 1.25), (1.0, 1.5)]]
        hook_holes = [[(2.0, 0.0), (3.0, -0.25), (3.0, 0.5)], [(2.0, 2.0), (3.0, 1.5), (3.0, 2.25)]]
        def moved(ring, dx, dy):
            return [(x + dx, y + dy) for x, y in ring]
        controls = [
            ("a hole touching its shell at four points", polygon(square, diamond),
             polygon(square, [(2.0, 4.0), (0.0, 2.0), (2.0, 0.0), (4.0, 2.0)]), False),
            ("a hole touching its shell at one point", polygon(square, diamond),
             polygon(square, diamond[:1] + [(0.0, 2.0)] + diamond[2:]), True),
            ("two holes and the shell touching in a cycle",
             polygon(square, [(2.0, h), (3.0, 1.0), (2.0, 2.0 - h)], [(2.0, 2.0 + h), (1.0, 3.0), (2.0, 4.0 - h)]),
             polygon(square, [(2.0, 0.0), (3.0, 1.0), (2.0, 2.0)], [(2.0, 2.0), (1.0, 3.0), (2.0, 4.0)]), False),
            ("a hole moved outside its shell", polygon(square, tiny), polygon(square, moved(tiny, 0.0, -3 * h)),
             False),
            ("a hole moved inside another hole", polygon(square, frame, moved(tiny, 0.0, 1.0 - 3 * h)),
             polygon(square, frame, moved(tiny, 0.0, 1.0)), False),
            ("two polygons touching at two points",
             WKB.multi(6, [polygon(left), polygon(moved(hook[:1], h, 0.0) + hook[1:3] + moved(hook[3:4], h, 0.0)
                                                  + hook[4:])]),
             WKB.multi(6, [polygon(left), polygon(hook)]), True),
            ("two polygons whose holes touch their shells where the polygons touch",
             WKB.multi(6, [polygon(left, *left_holes), polygon(hook, *hook_holes)]),
             WKB.multi(6, [polygon([(h, 0.0)] + left[1:], *left_holes), polygon(hook, *hook_holes)]), True),
        ]
        for label, expected, actual, equal in controls:
            with self.subTest(control=label):
                self.assertEqual(self.compare_buffer(actual.hex(), expected.hex(), polygon(square).hex(), 0.0), equal)

    def test_buffer_full_row_bags_and_provenance(self):
        import pyarrow.parquet as pq
        directory = ROOT / "crates/execution/tests/fixtures/geometry-functions"
        source = next(row["geom"].hex() for row in
                      pq.read_table(directory / "shapes.parquet", columns=["id", "geom"]).to_pylist() if row["id"] == 12)
        expected = next(line.split("\t")[2] for line in (directory / "buffers-quad-segs-4.tsv").read_text().splitlines()
                        if line.split("\t")[0] == "12")
        parts = [[list(map(BATCH.point, ring)) for ring in part[3]]
                 for part in TOOL.canonical(TOOL.decode(expected))[3]]
        scale = max(abs(v) for p in BATCH.coordinates(BATCH.geometry(source)) for v in p)
        tau = math.ldexp(max(scale, 0.25), -46)
        variants = []
        for delta in (0.0, 0.7 * tau, 1.4 * tau):
            changed = copy.deepcopy(parts)
            x, y = changed[1][0][1]
            changed[1][0][1] = (x, y + delta)
            variants.append(WKB.multi(6, [WKB.polygon([ring + ring[:1] for ring in part]) for part in changed]).hex())
        a, middle, far = variants
        row = lambda key, value: [key, value, r"\N"]
        sources = {"a": BATCH.geometry(source), "b": BATCH.geometry(source)}
        inputs = lambda table, column: sources
        batch = {"actual": [row("a", middle), row("a", a)], "expected": [row("a", a), row("a", far)],
                 "table": "t", "column": "geom", "distances": [None, -0.25, None], "areas": [None] * 3,
                 "ordered": False}
        self.assertEqual(BATCH.compare_batches([batch], inputs), [True])
        batch["actual"] = [row("a", a), row("a", a)]
        self.assertEqual(BATCH.compare_batches([batch], inputs), [False])
        batch["actual"] = [row("b", a), row("a", far)]
        batch["expected"] = [row("a", a), row("b", far)]
        self.assertEqual(BATCH.compare_batches([batch], inputs), [False])
        batch["actual"] = batch["expected"][::-1]
        self.assertEqual(BATCH.compare_batches([batch], inputs), [True])
        batch["ordered"] = True
        self.assertEqual(BATCH.compare_batches([batch], inputs), [False])
        batch["ordered"] = False
        batch["expected"] = [row("a", a), row("b", r"\N")]
        batch["actual"] = [row("a", r"\N"), row("b", a)]
        self.assertEqual(BATCH.compare_batches([batch], inputs), [False])
        batch["actual"] = batch["expected"][:1]
        self.assertEqual(BATCH.compare_batches([batch], inputs), [False])
        with self.assertRaises(ValueError):
            BATCH.compare_batches([dict(batch, actual=[row("c", a)])], inputs)

    def test_buffer_batch_reads_inline_sources(self):
        batch = {"actual": [["1", WKB.polygon([WKB.square(-1, -1, 1, 1)]).hex()]],
                 "expected": [["1", WKB.polygon([WKB.square(-1, -1, 1, 1)]).hex()]],
                 "sources": {"1": WKB.point((0, 0)).hex(), "2": None}, "distances": [None, 1.0],
                 "areas": [None, None], "ordered": True}
        self.assertEqual(BATCH.compare_batches([batch], None), [True])
        moved = dict(batch, actual=[["1", WKB.polygon([WKB.square(-1, -1, 1, 1.5)]).hex()]])
        self.assertEqual(BATCH.compare_batches([moved], None), [False])
        with self.assertRaises(ValueError):
            BATCH.compare_batches([dict(batch, actual=[["3", batch["actual"][0][1]]])], None)

    def test_centroid_cells_within_the_centroid_tolerance(self):
        import struct

        def point(x, y, srid=None):
            header = struct.pack("<BI", 1, 1 | (0x20000000 if srid else 0))
            return (header + (struct.pack("<I", srid) if srid else b"") + struct.pack("<dd", x, y)).hex()

        def polygon(ring):
            ring = ring + ring[:1]
            return (struct.pack("<BII", 1, 3, 1) + struct.pack("<I", len(ring)) +
                    b"".join(struct.pack("<dd", *p) for p in ring)).hex()

        def square(h):
            return polygon([(-h, -h), (h, -h), (h, h), (-h, h)])

        # MULTIPOINT((1 1),EMPTY): an EMPTY member decodes as NaN and sets no bound.
        empty_member = BATCH.geometry("0104000000020000000101000000000000000000f03f000000000000f03f"
                                      "0101000000000000000000f87f000000000000f87f")
        # A simple C-shaped ring, a ring that crosses itself with lobes of unequal area, and one whose lobes
        # cancel: zero area, so its centroid is the length rule's and held to the tolerance.
        c_shape = polygon([(0, 0), (4, 0), (4, 3), (0, 3), (0, 2), (3, 2), (3, 1), (0, 1)])
        bowtie = polygon([(0, 0), (2, 2), (2, 0), (0, 2.000001)])
        flat_bowtie = polygon([(0, 0), (4, 4), (4, 0), (0, 4)])
        sources = {"a": BATCH.geometry(square(1e6)), "wide": BATCH.geometry(square(1e308)), "b": None,
                   "m": empty_member, "c": BATCH.geometry(c_shape), "bowtie": BATCH.geometry(bowtie),
                   "flat-bowtie": BATCH.geometry(flat_bowtie)}
        tau = BATCH.centroid_tolerance(sources["a"])
        self.assertTrue(1e-7 <= tau < 1.01e-7)
        inputs = lambda table, column: sources

        def matches(actual, expected="0.0", centroids=(1,), key="a", areas=(None, None, 0.5)):
            batch = {"actual": [[key, actual, "1.5"]], "expected": [[key, expected, "1.5"]],
                     "table": "t", "column": "geom", "distances": [None] * 3, "areas": list(areas),
                     "centroids": list(centroids), "ordered": True}
            return BATCH.compare_batches([batch], inputs)[0]

        # The input's M, not the centroid's magnitude, sets the tolerance.
        self.assertTrue(matches(repr(0.5 * tau)))
        self.assertTrue(matches(repr(0.5 * tau), areas=(None, None, None)))
        self.assertFalse(matches(repr(2 * tau)))
        self.assertFalse(matches(repr(0.5 * tau), centroids=()))
        self.assertFalse(matches(repr(0.5 * tau), key="b"))
        self.assertFalse(matches("NaN"))
        self.assertFalse(matches(r"\N"))
        self.assertTrue(matches(point(0.5 * tau, 7.0, 4326), point(0.0, 7.0, 4326)))
        self.assertFalse(matches(point(0.0, 7.0 + 2 * tau, 4326), point(0.0, 7.0, 4326)))
        self.assertFalse(matches(point(0.0, float("nan"), 4326), point(0.0, 7.0, 4326)))
        self.assertFalse(matches(point(0.0, 7.0, 3857), point(0.0, 7.0, 4326)))
        self.assertTrue(matches(point(float("nan"), float("nan")), point(float("nan"), float("nan"))))
        self.assertTrue(matches(repr(1 + 5e-14), "1.0", key="m"))
        self.assertFalse(matches(repr(1 + 2e-13), "1.0", key="m"))
        self.assertTrue(matches(point(float("nan"), float("nan")).upper(), point(float("nan"), float("nan")), key="b"))
        # An all-digit Point hex is a Point, not a decimal ordinate.
        digits, last = point(4.333333333333334, 3.0), point(4.333333333333333, 3.0)
        self.assertTrue(digits.isdigit() and last.isdigit())
        self.assertTrue(matches(digits, last))
        self.assertFalse(matches(point(4.333333333333334 + 2 * tau, 3.0), last))
        # Finiteness suffices for non-simple rings of nonzero area; zero-area rings use the tolerance.
        held = BATCH.centroid_tolerance(sources["c"])
        self.assertTrue(matches(repr(0.5 * held), key="c"))
        self.assertFalse(matches(repr(2 * held), key="c"))
        self.assertTrue(matches(repr(1e3), key="bowtie"))
        self.assertFalse(matches("NaN", key="bowtie"))
        self.assertFalse(matches(repr(1e3), key="flat-bowtie"))
        # A row spanning the binary64 range keeps a finite tolerance and rejects a far centroid.
        self.assertFalse(matches(repr(1e300), key="wide"))
        self.assertTrue(matches(repr(1e294), key="wide"))
        with self.assertRaises(ValueError):
            matches(repr(0.0), centroids=(), areas=(None, None, None))
        for invalid in ([2], [3], ["1"]):
            with self.assertRaises(ValueError):
                matches(repr(0.0), centroids=invalid)
        # n counts each ring's closing vertex: the square has 5.
        self.assertEqual(tau, (1e-13 + 4 * 2.0 ** -53) * 1e6)

        def sourced(actual, sources, key="a"):
            batch = {"actual": [[key, actual]], "expected": [[key, "0.0"]], "table": "t", "column": "geom",
                     "distances": [None, None], "areas": [None, None], "centroids": [1],
                     "centroid_sources": sources, "ordered": True}
            return BATCH.compare_batches([batch], inputs)[0]

        # A box keeps M and has K 1 and 5 vertices; a literal replaces the row.
        self.assertEqual(BATCH.centroid_tolerance(sources["a"], envelope=True), tau)
        self.assertEqual(BATCH.centroid_tolerance(BATCH.geometry(point(3.0, 4.0)), envelope=True), 1e-13 * 4)
        self.assertTrue(sourced(repr(0.5 * tau), {"1": "envelope"}))
        self.assertFalse(sourced(repr(2 * tau), {"1": "envelope"}))
        self.assertTrue(sourced(repr(0.5e-13), {"1": square(1.0)}, key="b"))
        self.assertFalse(sourced(repr(0.5 * tau), {"1": square(1.0)}))
        for invalid in ({"2": "envelope"}, {"x": "envelope"}, {"1": 1}, {"1": "zz"}, ["envelope"]):
            with self.assertRaises((ValueError, TypeError)):
                sourced(repr(0.0), invalid)

        def beside(other, relative=(None, None, 1e-9)):
            batch = {"actual": [["a", "0.0", other]], "expected": [["a", "0.0", "0.780361288064513"]],
                     "table": "t", "column": "geom", "distances": [None] * 3, "areas": [None] * 3,
                     "centroids": [1], "relative": list(relative), "ordered": True}
            return BATCH.compare_batches([batch], inputs)[0]

        # A cell beside the centroid compares within its relative tolerance, else as exact text.
        self.assertTrue(beside("0.7803612880645131"))
        self.assertFalse(beside("0.7803612880645131", (None, None, None)))
        self.assertFalse(beside(repr(0.780361288064513 * (1 + 2e-9))))
        self.assertFalse(beside("NaN"))
        self.assertFalse(beside(r"\N"))
        for invalid in ((None, 1e-9, None), (None, None, 0.0), (None, None, float("inf")), (None, None, "1e-9"),
                        (None, None)):
            with self.assertRaises(ValueError):
                beside("0.780361288064513", invalid)

    def test_buffer_area_cells_within_tau_times_a_perimeter_bound(self):
        import pyarrow.parquet as pq
        directory = ROOT / "crates/execution/tests/fixtures/empty-member-operators"
        sources = {str(r["id"]): None if r["geometry"] is None else BATCH.geometry(r["geometry"].hex())
                   for r in pq.read_table(directory / "mline.parquet").to_pylist()}
        expected = [line.split("\t") for line in (directory / "derived-mline.tsv").read_text().splitlines()]
        # The engine's ST_Area(ST_Buffer(g, 0.5)) where it differs from the SQL oracle's in the last bits.
        engine = {"1": "5.74845358526444", "2": "8.764882850828744", "4": "2.1945748504376077"}
        actual = [row[:6] + [engine.get(row[0], row[6])] + row[7:] for row in expected]
        batch = {"actual": actual, "expected": expected, "table": "mline", "column": "geometry",
                 "distances": [None] * 8, "areas": [None] * 6 + [0.5, None], "ordered": False}
        inputs = lambda table, column: sources
        self.assertNotEqual(actual, expected)
        self.assertEqual(BATCH.compare_batches([batch], inputs), [True])
        self.assertEqual(expected[0][0], "1")
        for column, value in ((7, "79"), (6, repr(float(expected[0][6]) * (1 + 1e-9))), (6, r"\N"),
                              (6, "Infinity")):
            changed = [list(row) for row in actual]
            changed[0][column] = value
            self.assertEqual(BATCH.compare_batches([dict(batch, actual=changed)], inputs), [False])
        # tau = 2^-46 max(S, |d|) times 2 L + 2 pi |d| N, plus 2^-40 of the area: far from the origin the first
        # term decides, near it the second. A ring's closing segment counts.
        area, d = 2.1945748504376086, 0.5
        for start, polygonal in (((1e6, 1e6), False), ((1e6, 1e6), True), ((0.0, 0.0), False)):
            line = [start, (start[0] + 1.0, start[1] + 1.0)] + [(start[0], start[1] + 1.0)] * polygonal
            source = BATCH.geometry((WKB.polygon([line + line[:1]]) if polygonal else WKB.line(line)).hex())
            tau = math.ldexp(max(max(map(abs, line[1])), d), -46)
            length = 2 + math.sqrt(2.0) if polygonal else math.sqrt(2.0)
            bound = tau * (2 * length + 2 * math.pi * d * len(line)) + math.ldexp(area, -40)
            for factor, equal in ((0.9, True), (1.1, False)):
                rows = lambda value: [["1", repr(value)]]
                pair = {"actual": rows(area + factor * bound), "expected": rows(area), "table": "t",
                        "column": "geometry", "distances": [None, None], "areas": [None, d], "ordered": True}
                self.assertEqual(BATCH.compare_batches([pair], lambda table, column: {"1": source}), [equal])

    def test_decoder_rejects_incomplete_or_extra_records(self):
        with self.assertRaises((ValueError, struct.error)):
            TOOL.decode("0103000000")
        with self.assertRaises(ValueError):
            TOOL.decode("010300000000000000ff")


if __name__ == "__main__":
    unittest.main()
