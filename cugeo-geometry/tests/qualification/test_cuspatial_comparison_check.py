# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checker tests use independent Shapely pairs (STRtree-pruned brute force)."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
grid = importlib.import_module("cuspatial_comparison.grid")
workloads = importlib.import_module("cuspatial_comparison.workloads")
check = importlib.import_module("cuspatial_comparison.check")

SAMPLE = "n=4000,p=16,v=8,d=uniform,h=1,ps=1"
FULL = "n=3000,p=64,v=16,d=uniform,h=0,ps=1"
STRIDED = "n=2^19,p=16,v=8,d=uniform,h=0,ps=1"


def geos_pairs(predicate: str, ids: np.ndarray, xy: np.ndarray, polys) -> np.ndarray:
    shapes = shapely.from_ragged_array(shapely.GeometryType.POLYGON, np.stack([polys.x, polys.y], axis=1),
                                       (polys.vertex_offsets, polys.ring_offsets))
    found = shapely.STRtree(shapes).query(shapely.points(xy), predicate=predicate)
    pairs = np.stack([ids[found[0]], polys.ids[found[1]]], axis=1).astype(np.int64).reshape(-1, 2)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def truth(spec: str) -> np.ndarray:
    cell = grid.Cell.parse(spec)
    ids = np.arange(cell.point_count())
    return geos_pairs(cell.predicate, ids, grid.points_at(cell, ids), grid.polygons(cell))


class CheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fresh_out()

    def fresh_out(self) -> None:
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def base(self, sample: bool) -> Path:
        return self.out / "samples" if sample else self.out

    def sample(self, spec: str) -> np.ndarray:
        cell = grid.Cell.parse(spec)
        target = self.base(True) / cell.spec()
        workloads.export_sample(cell, *grid.sample_ids(cell, 1 << 20), target)
        _, ids, x, y, polys = workloads.read_sample(target)
        return geos_pairs(cell.predicate, ids, np.stack([x, y], axis=1), polys)

    def oracle(self, spec: str, pairs: np.ndarray | None = None) -> np.ndarray:
        expected = self.sample(spec)
        pairs = expected if pairs is None else pairs
        pq.write_table(pa.table({"point_id": pairs[:, 0], "poly_id": pairs[:, 1]}),
                       self.base(True) / spec / "postgis.parquet")
        return expected

    def record(self, side: str, spec: str, pairs: np.ndarray, *, sample: bool, rep: int = 0, **fields) -> dict:
        """A record and pairs file as cuspatial_side.py and cugeo_side.py write them; `fields` override."""
        base = self.base(sample)
        cell = grid.Cell.parse(spec)
        stride = 1 if sample else grid.sample_stride(cell)
        kept = pairs[pairs[:, 0] % stride == 0]
        name = f"pairs/{side}-{rep}-{abs(hash(spec))}.parquet"
        (base / "pairs").mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"point_id": kept[:, 0], "poly_id": kept[:, 1]}), base / name)
        iteration = {"build_ms": 1.0, "query_ms": 2.0, "pairs": len(pairs),
                     "pair_digest": grid.pair_digest(kept[:, 0], kept[:, 1])}
        if sample:
            manifest = json.loads((base / cell.spec() / "manifest.json").read_text())
            digests = {k: manifest[k] for k in ("points_digest", "polygons_digest")}
        else:
            digests = {"points_digest": grid.points_digest(cell),
                       "polygons_digest": grid.polygons_digest(grid.polygons(cell))}
        record = {"record": 1, "side": side, "cell": cell.spec(), "sample": sample, "status": "ok",
                  "sample_stride": stride, "context": {"pairs_file": name, "rep": rep},
                  "iterations": [iteration, dict(iteration)]} | digests | fields
        self.append(base, record)
        return record

    def append(self, base: Path, record: dict) -> None:
        base.mkdir(parents=True, exist_ok=True)
        with (base / "records.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    def replace_last(self, base: Path, record: dict) -> None:
        lines = (base / "records.jsonl").read_text().splitlines()
        (base / "records.jsonl").write_text("\n".join(lines[:-1] + [json.dumps(record)]) + "\n")

    def run_check(self, *extra: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with mock.patch.object(sys, "argv", ["check.py", "--out", str(self.out), *extra]):
                code = check.main()
        return code, stdout.getvalue(), stderr.getvalue()

    def both(self, spec: str, pairs: np.ndarray, *, sample: bool) -> None:
        for side in ("cuspatial", "cugeo"):
            self.record(side, spec, pairs, sample=sample)

    def test_engines_matching_the_reference_pass(self) -> None:
        expected = self.oracle(SAMPLE)
        self.both(SAMPLE, expected, sample=True)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertEqual(out.split("\t")[2:4], ["match", "match\n"])

    def test_a_cugeo_pair_missing_from_a_sample_fails(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cuspatial", SAMPLE, expected, sample=True)
        self.record("cugeo", SAMPLE, expected[1:], sample=True)
        self.assertEqual(self.run_check()[0], 1)

    def test_a_cugeo_pair_the_reference_lacks_fails(self) -> None:
        expected = self.sample(SAMPLE)
        self.oracle(SAMPLE, expected[1:])
        self.both(SAMPLE, expected, sample=True)
        self.assertEqual(self.run_check()[0], 1)

    def test_a_duplicated_cugeo_pair_on_a_sample_fails(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cuspatial", SAMPLE, expected, sample=True)
        self.record("cugeo", SAMPLE, np.concatenate([expected[:1], expected]), sample=True)
        code, out, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("MISMATCH extra 1 missing 0", out)

    def test_a_sample_that_is_not_a_subset_of_its_cell_fails(self) -> None:
        for part in ("points", "polygons"):
            with self.subTest(part=part):
                self.fresh_out()
                expected = self.oracle(SAMPLE)
                target = self.base(True) / SAMPLE
                manifest, ids, x, y, polys = workloads.read_sample(target)
                if part == "points":
                    x = x.copy()
                    x[0] = np.nextafter(x[0], np.inf)
                    pq.write_table(workloads.points_table(ids, x, y), target / "points.parquet")
                    manifest["points_digest"] = grid.subset_points_digest(ids, x, y)
                else:
                    polys.x = polys.x.copy()
                    polys.x[0] = np.nextafter(polys.x[0], np.inf)
                    pq.write_table(workloads.polygons_table(polys), target / "polygons.parquet")
                    manifest["polygons_digest"] = grid.polygons_digest(polys)
                (target / "manifest.json").write_text(json.dumps(manifest))
                self.both(SAMPLE, expected, sample=True)
                code, _, err = self.run_check()
                self.assertEqual(code, 2)
                self.assertIn("not a subset", err)

    def test_a_sample_relabelled_as_another_cell_fails(self) -> None:
        relabelled = "n=5000,p=16,v=8,d=uniform,h=1,ps=1"
        expected = self.oracle(SAMPLE)
        (self.base(True) / SAMPLE).rename(self.base(True) / relabelled)
        self.both(relabelled, expected, sample=True)
        code, _, err = self.run_check()
        self.assertEqual(code, 2)
        self.assertIn(f"manifest names {SAMPLE}, the records {relabelled}", err)

    def test_a_missing_pairs_file_of_an_ok_sample_record_fails_beside_a_capacity_status(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cugeo", SAMPLE, expected, sample=True)
        self.append(self.base(True), {"record": 1, "side": "cuspatial", "cell": SAMPLE, "sample": True,
                                      "status": "out_of_memory", "iterations": []})
        later = self.record("cuspatial", SAMPLE, expected, sample=True, rep=1)
        self.assertEqual(self.run_check()[0], 0)
        (self.base(True) / later["context"]["pairs_file"]).unlink()
        code, _, err = self.run_check()
        self.assertEqual(code, 2)
        self.assertIn("unreadable", err)

    def test_a_strided_ok_sample_record_fails_when_neither_side_is_all_ok(self) -> None:
        self.both(FULL, truth(FULL), sample=False)
        expected = self.oracle(SAMPLE)
        for side in ("cugeo", "cuspatial"):
            self.append(self.base(True), {"record": 1, "side": side, "cell": SAMPLE, "sample": True,
                                          "status": "out_of_memory", "iterations": []})
        record = self.record("cuspatial", SAMPLE, expected, sample=True, rep=1)
        self.assertEqual(self.run_check()[0], 1)
        self.replace_last(self.base(True), record | {"sample_stride": 2})
        code, _, err = self.run_check()
        self.assertEqual(code, 2)
        self.assertIn("strided sample", err)

    def test_a_sample_whose_reference_graded_another_input_fails(self) -> None:
        expected = self.oracle(SAMPLE)
        manifest = self.base(True) / SAMPLE / "manifest.json"
        manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"points_digest": "1" * 64}))
        self.both(SAMPLE, expected, sample=True)
        self.assertEqual(self.run_check()[0], 2)

    def test_a_sample_record_whose_count_is_not_its_pairs_fails(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cuspatial", SAMPLE, expected, sample=True)
        record = self.record("cugeo", SAMPLE, expected, sample=True)
        record["iterations"] = [dict(i, pairs=i["pairs"] + 1) for i in record["iterations"]]
        self.replace_last(self.base(True), record)
        self.assertEqual(self.run_check()[0], 2)

    def test_cugeo_not_ok_on_a_sample_fails(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cuspatial", SAMPLE, expected, sample=True)
        self.append(self.base(True), {"record": 1, "side": "cugeo", "cell": SAMPLE, "sample": True,
                                      "status": "out_of_memory", "iterations": []})
        code, out, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("\tout_of_memory\tmatch", out)

    def test_cuspatial_boundary_differences_are_classified_not_failed(self) -> None:
        spec = "b=intersects"
        expected = self.oracle(spec)
        self.record("cugeo", spec, expected, sample=True)
        cell = grid.Cell.parse(spec)
        polys = grid.polygons(cell)
        shapes = shapely.from_ragged_array(shapely.GeometryType.POLYGON, np.stack([polys.x, polys.y], axis=1),
                                           (polys.vertex_offsets, polys.ring_offsets))
        points = shapely.points(grid.points_at(cell, expected[:, 0]))
        off = shapely.intersects(shapely.boundary(shapes[expected[:, 1]]), points)
        self.assertTrue(off.any() and not off.all())
        self.record("cuspatial", spec, expected[~off], sample=True)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn(f"missing {off.sum()} boundary {off.sum()}", out)

    def test_cuspatial_hole_differences_are_classified(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cugeo", SAMPLE, expected, sample=True)
        _, ids, x, y, polys = workloads.read_sample(self.base(True) / SAMPLE)
        hole = shapely.Polygon(np.stack([polys.x[polys.vertex_offsets[1]:polys.vertex_offsets[2]],
                                         polys.y[polys.vertex_offsets[1]:polys.vertex_offsets[2]]], axis=1))
        inside = ids[shapely.intersects(hole, shapely.points(np.stack([x, y], axis=1)))]
        self.assertTrue(len(inside))
        wrong = np.concatenate([expected, np.stack([inside, np.full_like(inside, polys.ids[0])], axis=1)])
        self.record("cuspatial", SAMPLE, wrong[np.lexsort((wrong[:, 1], wrong[:, 0]))], sample=True)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn(f"extra {len(inside)} missing 0 holes {len(inside)}", out)

    def test_orientation_needs_evidence(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cugeo", SAMPLE, expected, sample=True)
        polys = workloads.read_sample(self.base(True) / SAMPLE)[4]
        on_clockwise = np.isin(expected[:, 1], polys.ids[check.clockwise(polys)])
        self.assertTrue(on_clockwise.any() and not on_clockwise.all())
        self.record("cuspatial", SAMPLE, expected[~on_clockwise], sample=True)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn(f"orientation {on_clockwise.sum()}", out)

        self.fresh_out()
        expected = self.oracle(SAMPLE)
        self.record("cugeo", SAMPLE, expected, sample=True)
        self.record("cuspatial", SAMPLE, np.delete(expected, np.flatnonzero(on_clockwise)[:1], axis=0), sample=True)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn("missing 1 other 1", out)
        self.assertNotIn("orientation", out)

    def test_an_unstable_cuspatial_sample_has_no_classes(self) -> None:
        expected = self.oracle(SAMPLE)
        self.record("cugeo", SAMPLE, expected, sample=True)
        record = self.record("cuspatial", SAMPLE, expected[1:], sample=True)
        record["iterations"][1] |= {"pairs": len(expected),
                                    "pair_digest": grid.pair_digest(expected[:, 0], expected[:, 1])}
        self.replace_last(self.base(True), record)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertTrue(out.endswith(f"\tmatch\tunstable counts {len(expected) - 1}/{len(expected)}\n"), out)

    def test_full_size_engines_agreeing_pass(self) -> None:
        self.both(FULL, truth(FULL), sample=False)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn("\tmatch\tmatch", out)

    def test_full_size_engines_writing_the_same_pairs_in_another_order_pass(self) -> None:
        expected = truth(FULL)
        self.record("cuspatial", FULL, expected[::-1], sample=False)
        self.record("cugeo", FULL, expected, sample=False)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn("\tmatch\tmatch", out)

    def unstable(self, side: str, expected: np.ndarray) -> None:
        """A record of `side` whose second iteration returned one pair fewer."""
        record = self.record(side, FULL, expected, sample=False)
        record["iterations"][1] |= {"pairs": len(expected) - 1,
                                    "pair_digest": grid.pair_digest(expected[1:, 0], expected[1:, 1])}
        self.replace_last(self.out, record)

    def test_an_unstable_cuspatial_is_reported_with_its_counts(self) -> None:
        expected = truth(FULL)
        self.record("cugeo", FULL, expected, sample=False)
        self.unstable("cuspatial", expected)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn(f"\tmatch\tunstable counts {len(expected) - 1}/{len(expected)}", out)

    def test_an_unstable_cugeo_fails(self) -> None:
        expected = truth(FULL)
        self.record("cuspatial", FULL, expected, sample=False)
        self.unstable("cugeo", expected)
        code, out, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("UNSTABLE unstable counts", out)

    def test_records_kept_at_different_strides_fail(self) -> None:
        self.record("cuspatial", FULL, truth(FULL), sample=False)
        self.record("cugeo", FULL, truth(FULL), sample=False, sample_stride=2)
        self.assertEqual(self.run_check()[0], 2)

    def test_a_duplicated_cugeo_pair_at_full_size_fails(self) -> None:
        expected = truth(FULL)
        self.record("cuspatial", FULL, expected, sample=False)
        self.record("cugeo", FULL, np.concatenate([expected[:1], expected]), sample=False)
        code, out, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("UNDECIDED 1 disputed pairs", out)

    def test_a_full_size_dispute_stays_undecided(self) -> None:
        expected = truth(FULL)
        self.record("cuspatial", FULL, expected[1:], sample=False)
        self.record("cugeo", FULL, expected, sample=False)
        code, out, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("UNDECIDED 1 disputed pairs", out)

    def test_a_count_difference_the_sampled_pairs_cannot_decide_fails(self) -> None:
        expected = truth(STRIDED)
        self.assertGreater(grid.sample_stride(grid.Cell.parse(STRIDED)), 1)
        self.record("cuspatial", STRIDED, expected, sample=False)
        record = self.record("cugeo", STRIDED, expected, sample=False)
        record["iterations"] = [dict(i, pairs=i["pairs"] + 1) for i in record["iterations"]]
        self.replace_last(self.out, record)
        code, out, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn(f"UNDECIDED count {len(expected) + 1} vs {len(expected)}", out)

    def test_a_full_size_count_not_its_unstrided_pairs_fails(self) -> None:
        expected = truth(FULL)
        self.assertEqual(grid.sample_stride(grid.Cell.parse(FULL)), 1)
        self.record("cuspatial", FULL, expected, sample=False)
        record = self.record("cugeo", FULL, expected, sample=False)
        record["iterations"] = [dict(i, pairs=i["pairs"] + 1) for i in record["iterations"]]
        self.replace_last(self.out, record)
        self.assertEqual(self.run_check()[0], 2)

    def test_cuspatial_limits_and_invalid_output_are_reported_and_an_error_fails(self) -> None:
        self.both(FULL, truth(FULL), sample=False)
        oom = {"record": 1, "side": "cuspatial", "cell": "n=4000,p=64,v=16,d=uniform,h=0,ps=1", "sample": False,
               "status": "out_of_memory", "iterations": []}
        self.append(self.out, oom)
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn("not compared\tmissing\tout_of_memory", out)
        self.append(self.out, oom | {"cell": "n=5000,p=64,v=16,d=uniform,h=0,ps=1", "status": "size_limit"})
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn("not compared\tmissing\tsize_limit", out)
        self.append(self.out, oom | {"cell": "n=6000,p=64,v=16,d=uniform,h=0,ps=1", "status": "invalid_output"})
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn("not compared\tmissing\tinvalid_output", out)
        self.append(self.out, oom | {"side": "cugeo", "status": "error"})
        self.assertEqual(self.run_check()[0], 1)

    def test_an_error_after_a_capacity_status_fails(self) -> None:
        self.both(FULL, truth(FULL), sample=False)
        oom = {"record": 1, "side": "cuspatial", "cell": "n=4000,p=64,v=16,d=uniform,h=0,ps=1", "sample": False,
               "status": "out_of_memory", "iterations": []}
        self.append(self.out, oom)
        self.assertEqual(self.run_check()[0], 0)
        self.append(self.out, oom | {"status": "error"})
        code, out, _ = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("not compared\tmissing\terror", out)

    def test_nothing_compared_fails(self) -> None:
        self.assertEqual(self.run_check()[0], 2)
        self.append(self.out, {"record": 1, "side": "cugeo", "cell": FULL, "sample": False,
                               "status": "out_of_memory", "iterations": []})
        self.assertEqual(self.run_check()[0], 2)

    def test_unrecognized_records_fail(self) -> None:
        good = self.record("cugeo", FULL, truth(FULL), sample=False)
        without_sample = {k: v for k, v in good.items() if k != "sample"}
        for bad in (good | {"record": 2}, good | {"status": "fine"}, good | {"status": "invalid_output"},
                    good | {"status": "size_limit"}, good | {"cell": "n=1,q=2"}, good | {"sample": True},
                    without_sample, good | {"iterations": []}, good | {"points_digest": "beef"}):
            with self.subTest(bad={k: bad.get(k) for k in set(bad) | set(good) if bad.get(k) != good.get(k)}):
                (self.out / "records.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
                self.assertEqual(self.run_check()[0], 2)

    def test_records_of_different_inputs_fail(self) -> None:
        self.record("cuspatial", FULL, truth(FULL), sample=False, points_digest="0" * 64)
        self.record("cugeo", FULL, truth(FULL), sample=False)
        self.assertEqual(self.run_check()[0], 2)

    def test_a_pairs_file_not_holding_its_digest_fails(self) -> None:
        expected = truth(FULL)
        self.record("cuspatial", FULL, expected, sample=False)
        record = self.record("cugeo", FULL, expected, sample=False)
        kept = expected[expected[:, 0] % record["sample_stride"] == 0].copy()
        kept[0, 1] += 1
        pq.write_table(pa.table({"point_id": kept[:, 0], "poly_id": kept[:, 1]}),
                       self.out / record["context"]["pairs_file"])
        code, _, err = self.run_check()
        self.assertEqual(code, 2)
        self.assertIn("does not hold its digest", err)

    def test_a_fractional_pair_id_fails(self) -> None:
        expected = truth(FULL)
        self.record("cuspatial", FULL, expected, sample=False)
        record = self.record("cugeo", FULL, expected, sample=False)
        kept = expected[expected[:, 0] % record["sample_stride"] == 0].astype(np.float64)
        kept[0, 0] += 0.5
        pq.write_table(pa.table({"point_id": kept[:, 0], "poly_id": kept[:, 1]}),
                       self.out / record["context"]["pairs_file"])
        code, _, err = self.run_check()
        self.assertEqual(code, 2)
        self.assertIn("expected integers", err)

    def test_a_missing_pairs_file_of_an_ok_record_fails_when_the_other_side_reports_capacity(self) -> None:
        self.both(FULL, truth(FULL), sample=False)
        other = "n=4000,p=64,v=16,d=uniform,h=0,ps=1"
        record = self.record("cugeo", other, truth(other), sample=False)
        self.append(self.out, {"record": 1, "side": "cuspatial", "cell": other, "sample": False,
                               "status": "out_of_memory", "iterations": []})
        code, out, _ = self.run_check()
        self.assertEqual(code, 0)
        self.assertIn(f"{other}\tnot compared\tok\tout_of_memory", out)
        (self.out / record["context"]["pairs_file"]).unlink()
        code, _, err = self.run_check()
        self.assertEqual(code, 2)
        self.assertIn("unreadable", err)

    def test_a_missing_repetition_pairs_file_fails(self) -> None:
        expected = truth(FULL)
        self.both(FULL, expected, sample=False)
        later = self.record("cugeo", FULL, expected, sample=False, rep=1)
        self.assertEqual(self.run_check()[0], 0)
        (self.out / later["context"]["pairs_file"]).unlink()
        code, _, err = self.run_check()
        self.assertEqual(code, 2)
        self.assertIn("unreadable", err)


class SampleTests(unittest.TestCase):
    def test_a_sample_is_its_cells_points_and_every_polygon_they_can_meet_within_its_budget(self) -> None:
        for spec in (SAMPLE, FULL, "n=2^16,p=4096,v=64,d=clustered,h=1,ps=1", "b=within"):
            with self.subTest(spec=spec):
                cell = grid.Cell.parse(spec)
                point_ids, poly_ids = grid.sample_ids(cell, 64 << 10)
                self.assertTrue(len(point_ids) and len(poly_ids))
                self.assertTrue(np.all(np.diff(point_ids) > 0) and np.all(np.diff(poly_ids) > 0))
                polys = grid.polygons(cell)
                chosen = grid.select(polys, poly_ids)
                rings = np.diff(chosen.ring_offsets)
                vertices = np.diff(chosen.vertex_offsets)
                self.assertLessEqual(21 * len(point_ids) + 9 * len(poly_ids) + 4 * rings.sum() + 16 * vertices.sum(),
                                     64 << 10)
                xy = grid.points_at(cell, point_ids)
                boxes = grid.polygon_boxes(polys)
                meets = np.any(np.all((boxes[None, :, :2] <= xy[:, None]) & (boxes[None, :, 2:] >= xy[:, None]),
                                      axis=2), axis=0)
                self.assertTrue(set(polys.ids[meets].tolist()) <= set(poly_ids.tolist()))


if __name__ == "__main__":
    unittest.main()
