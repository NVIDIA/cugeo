# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Service-free checks of the pilot timing gate on stored full answers (before and after the timed
run), its deliberate-corruption and omitted-cell controls against the corpus, the engines'
dispositions and cuGeo's residency counts."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import pyarrow as pa
import pyarrow.compute
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import pilot_workflow_timing as timing  # noqa: E402

UNTIMED = {"cold_s", "warm_s", "warm_median_s"}


def outcome(*rows):
    return {"runs": [{"rows": count, "seconds": 1.0 + index} for index, count in enumerate(rows)]}


def parcel_answer():
    """The retained PostGIS answer of the parcel workflow's overlay stage, and its case."""
    from tests import test_cugeo as pilot
    owner = pilot._pilot_owners()["parcel"]
    case = next(c for c in owner.check_assets()["cases"] if c["name"] == "overlap")
    return pq.read_table(owner.FIXTURE / "overlap-overlay.parquet"), case


ANSWER, CASE = parcel_answer()
PLAN = {"case": "overlap", "declaration": CASE, "tables": {},
        "staged": [("a", "w_a", "SELECT 1"), ("b", "w_b", "SELECT * FROM w_a"), ("c", "w_c", "SELECT * FROM w_b")],
        "complete": [("c", None, "SELECT 1")]}
STEPS = [("complete", "complete"), ("staged", "a"), ("staged", "b"), ("staged", "c")]


def corrupted(kind):
    """ANSWER with its row count kept: `payload` changes a zone_type, `geometry` swaps a geometry,
    `missing` drops a row."""
    rows = ANSWER.to_pylist()
    if kind == "payload":
        rows[0] = dict(rows[0], zone_type=rows[0]["zone_type"] + 1)
    elif kind == "geometry":
        rows[0] = dict(rows[0], geometry=next(r["geometry"] for r in rows if r["geometry"] != rows[0]["geometry"]))
    elif kind == "missing":
        rows.pop()
    return pa.Table.from_pylist(rows, schema=ANSWER.schema)


class Gate(unittest.TestCase):
    def test_a_matching_result_is_timed(self):
        row = timing.step_row(3, outcome(3, 3, 3))
        self.assertEqual((row["status"], row["rows"], row["cold_s"], row["warm_s"], row["warm_median_s"]),
                         ("timed", 3, 1.0, [2.0, 3.0], 2.5))

    def test_a_timed_run_with_another_count_is_incorrect_and_untimed(self):
        row = timing.step_row(3, outcome(3, 2, 3))
        self.assertEqual((row["status"], row["reason"]), ("incorrect", "row count 2 differs from PostGIS 3"))
        self.assertFalse(UNTIMED & set(row))

    def test_a_step_without_a_stored_answer_is_unverified_whatever_its_count(self):
        row = timing.step_row(None, outcome(3, 3))
        self.assertEqual((row["status"], row["reason"], row["rows"]),
                         ("unverified", "no stored PostGIS answer", 3))
        self.assertFalse(UNTIMED & set(row))

    def test_a_value_difference_is_incorrect_whatever_the_count(self):
        row = timing.step_row(3, outcome(3, 3), "zone_type differs")
        self.assertEqual((row["status"], row["reason"]), ("incorrect", "zone_type differs"))
        self.assertFalse(UNTIMED & set(row))

    def test_a_step_that_did_not_run_keeps_its_class_untimed(self):
        for key, value, status in (("error", {"disposition": "resource-limit"}, "resource-limit"),
                                   ("error", {"message": "x"}, "error"), ("cannot run", "r", "unsupported"),
                                   ("timeout", "r", "timeout"), ("not run", "r", "not run"),
                                   ("unavailable", "r", "unavailable")):
            with self.subTest(key=key, status=status):
                row = timing.step_row(3, {"runs": [], key: value})
                self.assertEqual((row["status"], row["reason"]), (status, value))
                self.assertFalse(UNTIMED & set(row))


class ValueGate(unittest.TestCase):
    """The stored-answer gate's deliberate-corruption controls on a retained PostGIS answer."""

    def compare(self, table):
        return timing.compare("parcel", CASE, "overlay", table, ANSWER)

    def test_the_answer_itself_passes(self):
        self.assertIsNone(self.compare(ANSWER))

    def test_each_corruption_fails(self):
        rows = ANSWER.to_pylist()
        duplicated = pa.Table.from_pylist(rows + rows[:1], schema=ANSWER.schema)
        wrong_id = pa.Table.from_pylist([dict(rows[0], parcel_id=rows[0]["parcel_id"] + 1000)] + rows[1:],
                                        schema=ANSWER.schema)
        for name, table in (("payload", corrupted("payload")), ("geometry", corrupted("geometry")),
                            ("missing row", corrupted("missing")), ("multiplicity", duplicated),
                            ("wrong ID", wrong_id)):
            with self.subTest(corruption=name):
                self.assertIsNotNone(self.compare(table))

    def test_partitions_give_the_single_process_verdict(self):
        rows = ANSWER.to_pylist()
        duplicated = pa.Table.from_pylist(rows + rows[:1], schema=ANSWER.schema)
        for name, table in (("answer", ANSWER), ("payload", corrupted("payload")),
                            ("geometry", corrupted("geometry")), ("multiplicity", duplicated)):
            with self.subTest(table=name):
                whole = timing.compare("parcel", CASE, "overlay", table, ANSWER, parts=1)
                split = timing.compare("parcel", CASE, "overlay", table, ANSWER, parts=3)
                self.assertEqual(whole is None, split is None)
                self.assertEqual(whole is None, name == "answer")

    def test_schema_differences_fail(self):
        renamed = ANSWER.rename_columns(["parcel", "zone_id", "zone_type", "geometry"])
        self.assertIn("columns", self.compare(renamed))
        widened = ANSWER.cast(pa.schema([pa.field("parcel_id", pa.int64()), pa.field("zone_id", pa.int64()),
                                         pa.field("zone_type", pa.int64()), pa.field("geometry", pa.binary())]))
        self.assertIn("types", self.compare(widened))

    def test_geom_and_large_types_compare_as_their_plain_forms(self):
        actual = ANSWER.rename_columns(["parcel_id", "zone_id", "zone_type", "geom"]).cast(pa.schema([
            ("parcel_id", pa.int64()), ("zone_id", pa.int64()), ("zone_type", pa.int32()), ("geom", pa.large_binary())]))
        self.assertIsNone(self.compare(actual))

    def test_columns_keep_the_large_type_only_when_the_plain_type_does_not_fit(self):
        import numpy
        gib = 1 << 30
        data = pa.py_buffer(numpy.zeros(2 * gib + 4, dtype=numpy.uint8))
        offsets = pa.array([0, gib, 2 * gib, 2 * gib + 4], pa.int64()).buffers()[1]
        big = pa.Array.from_buffers(pa.large_binary(), 3, [None, offsets, data])
        plain = timing._plain(pa.table({"geom": big, "name": pa.array([b"a", b"bc", b"a"], pa.large_binary())}))
        self.assertEqual(plain.schema.names, ["geometry", "name"])
        self.assertEqual(plain.schema.field("geometry").type, pa.large_binary())
        self.assertEqual(plain.schema.field("name").type, pa.binary())
        self.assertEqual(plain.column("geometry")[2].as_py(), b"\0" * 4)
        self.assertEqual(pa.compute.binary_length(plain.column("geometry")).to_pylist(), [gib, gib, 4])
        self.assertEqual(plain.column("name").to_pylist(), [b"a", b"bc", b"a"])

    def test_offset_width_is_not_a_type_difference(self):
        wide = ANSWER.cast(pa.schema([f.with_type(pa.large_binary() if f.type == pa.binary() else f.type)
                                      for f in ANSWER.schema]))
        self.assertNotEqual(wide.schema.types, ANSWER.schema.types)
        for parts in (1, 3):
            with self.subTest(parts=parts), mock.patch.object(timing, "_plain", side_effect=lambda t: t):
                self.assertIsNone(timing.compare("parcel", CASE, "overlay", wide, ANSWER, parts=parts))
                self.assertIsNotNone(timing.compare("parcel", CASE, "overlay", corrupted("payload").cast(wide.schema),
                                                    ANSWER, parts=parts))
        text = pa.table({"s": pa.array(["a"], pa.large_string())})
        self.assertEqual([timing._width_free(t) for t in text.schema.types], [pa.string()])
        self.assertEqual(timing._width_free(pa.int64()), pa.int64())


def tiny_case_answers():
    """(workflow, case, complete stage, input paths, stored answer) of every tiny case of each
    workflow GeoPandas implements."""
    import pilot_workflow_dataframes as frames
    from tests import test_cugeo as pilot
    for workflow in frames.GEOPANDAS:
        for case in pilot._pilot_owners()[workflow].check_assets()["cases"]:
            stage = pilot._pilot_queries(workflow, case, "complete")[-1][0]
            paths = {name: table.path for name, table in pilot._pilot_sources(workflow, case).items()}
            yield workflow, case, stage, paths, pilot._pilot_reference(workflow, case["name"], stage)[3]


class GeopandasCompleteForms(unittest.TestCase):
    """GeoPandas' complete forms against the stored PostGIS answers of the tiny cases."""

    def test_every_tiny_case_matches_its_stored_answer(self):
        import pilot_workflow_dataframes as frames
        cases = list(tiny_case_answers())
        self.assertEqual(len(cases), 39)
        self.assertGreater(sum(answer.num_rows == 0 for *_, answer in cases), 0)
        for workflow, case, stage, paths, answer in cases:
            with self.subTest(workflow=workflow, case=case["name"]):
                self.assertIsNone(timing.compare(workflow, case, stage, frames.GEOPANDAS[workflow](paths, case),
                                                 answer))

    def test_insurance_breaks_flood_ratio_ties_by_the_lower_zone_id(self):
        import pilot_workflow_dataframes as frames
        workflow, case, stage, paths, answer = next(c for c in tiny_case_answers()
                                                    if c[0] == "insurance" and c[4].num_rows)
        zones = pq.read_table(paths["flood_zones"])
        copies = zones.set_column(0, "zone_id", pa.compute.add(zones["zone_id"], 1000)).cast(zones.schema)
        for order, table in (("copies after", pa.concat_tables([zones, copies])),
                             ("copies before", pa.concat_tables([copies, zones]))):
            with self.subTest(order=order), tempfile.TemporaryDirectory() as scratch:
                path = Path(scratch) / "flood_zones.parquet"
                pq.write_table(table, path)
                result = frames.GEOPANDAS[workflow](dict(paths, flood_zones=str(path)), case)
                self.assertIsNone(timing.compare(workflow, case, stage, result, answer))


class ChildFailure(unittest.TestCase):
    FORMS = {"staged": PLAN["staged"]}
    RAN = [{"form": "staged", "run": 0, "index": 0, "step": "a", "rows": 5, "seconds": 0.1}]

    def test_a_killed_child_times_out_the_stage_it_was_running(self):
        steps = timing.outcomes(self.FORMS, self.RAN + [{"failure": "killed after 850 s", "kind": "timeout"}])
        self.assertEqual((steps["staged", "b"], steps["staged", "c"]),
                         ({"timeout": "killed after 850 s"}, {"not run": "killed after 850 s"}))

    def test_a_child_that_exits_leaves_its_later_stages_not_run(self):
        steps = timing.outcomes(self.FORMS, self.RAN + [{"failure": "timeout handler exited 1", "kind": "exit"}])
        self.assertEqual(steps["staged", "b"], {"not run": "timeout handler exited 1"})

    def test_a_timeout_kills_the_process_the_child_started(self):
        wrapper = ("import json, subprocess, sys; "
                   "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
                   "print(json.dumps({'engine_pid': p.pid}), flush=True); p.wait()")
        with mock.patch.object(timing, "_foreign", lambda own: set()):
            events, _ = timing.run_child([sys.executable, "-c", wrapper], {}, timeout=2.0)
        self.assertEqual(events[-1], {"failure": "killed after 2 s", "kind": "timeout"})
        engine = Path(f"/proc/{events[0]['engine_pid']}/stat")
        deadline = time.monotonic() + 10
        while engine.exists() and engine.read_text().split()[2] != "Z" and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertTrue(not engine.exists() or engine.read_text().split()[2] == "Z")

    def test_an_engine_that_cannot_be_imported_leaves_every_step_unavailable(self):
        steps = timing.outcomes(self.FORMS, [{"unavailable": "ModuleNotFoundError: geopandas"}])
        self.assertEqual({key: timing.engine_row(o)["status"] for key, o in steps.items()},
                         dict.fromkeys(steps, "unavailable"))


class Children:
    """The engine process boundary: each child answers every query of its forms with the table
    `tables` gives its step (default ANSWER), in one run plus `repeat` more, writing it as the
    step's result under `capture`; each call's engine and spec are kept. The untimed cuGeo check
    (`repeat` 0) fails as `check` says: `("error", step)` raises a query error at that staged
    step, `("killed", step)` ends the child at it as a timeout kill, and `("silent", step)` emits
    nothing for it."""

    def __init__(self, tables=None, check=None):
        self.tables, self.check, self.calls = tables or {}, check, []

    def __call__(self, command, spec, timeout, quiet_wait=0.0):
        self.calls.append((command[-1], spec))
        events = []
        checking = command[-1] == "cugeo" and spec["repeat"] == 0 and self.check is not None
        for form, queries in spec["forms"].items():
            for run in range(spec["repeat"] + 1):
                for index, (name, _, _, cannot) in enumerate(queries):
                    step = "complete" if form == "complete" else name
                    if checking and form == "staged" and name == self.check[1]:
                        if self.check[0] == "error":
                            events.append({"form": form, "index": index, "step": name,
                                           "error": {"disposition": "unsupported",
                                                     "refusal_class": "missing_capability"}})
                            continue
                        if self.check[0] == "killed":
                            events.append({"failure": "killed after 60 s", "kind": "timeout"})
                            return events, {"gpu_shared": False, "loadavg": (0.0, 0.0, 0.0)}
                        continue
                    if cannot is not None:
                        if run == 0:
                            events.append({"form": form, "index": index, "step": name, "cannot run": cannot})
                        continue
                    table = self.tables.get((form, step), ANSWER)
                    event = {"form": form, "run": run, "index": index, "step": name, "rows": table.num_rows,
                             "seconds": 0.01}
                    if spec.get("capture"):
                        path = Path(spec["capture"]) / f"{form}-{index}.parquet"
                        pq.write_table(table, path)
                        event["captured"] = str(path)
                    events.append(event)
        return events, {"gpu_shared": False, "loadavg": (0.0, 0.0, 0.0)}

    def timed(self, engine="cugeo"):
        return [spec for name, spec in self.calls if name == engine and spec["repeat"] > 0]


def gated_records(tables=None, check=None, *, answered=STEPS, plan=PLAN, engines=("cugeo",)):
    """Records of the parcel workflow at 10K whose stored answer is ANSWER for each step of `answered`."""
    children = Children(tables, check)
    with tempfile.TemporaryDirectory() as scratch, mock.patch.object(timing, "run_child", children):
        stored = Path(scratch) / "answers" / "10000" / "parcel"
        (stored / "answers").mkdir(parents=True)
        for form, step in answered:
            path = stored / "complete.parquet" if form == "complete" else stored / "answers" / f"w_{step}.parquet"
            pq.write_table(ANSWER, path)
        args = SimpleNamespace(postgis_answers=Path(scratch) / "answers", work=Path(scratch), sedona_project=Path(scratch),
                               repeat=2, engine_timeout=60.0, quiet_wait=0.0, engine=list(engines),
                               cugeo_memory_limit=None)
        records = [dict(record, scale=10_000) for record in timing.time_workflow(10_000, "parcel", plan, args)]
    steps = {(r["engine"], r["form"], st["step"]): st for r in records for st in r["stages"]}
    return children, records, steps


def statuses(steps, engine="cugeo"):
    return {(form, step): stage["status"] for (e, form, step), stage in steps.items() if e == engine}


class AnswerCheckBeforeTiming(unittest.TestCase):
    def test_a_differing_result_keeps_the_timed_child_from_starting(self):
        children, _, steps = gated_records(dict.fromkeys(STEPS, corrupted("missing")))
        self.assertEqual(children.timed(), [])
        self.assertEqual(set(statuses(steps).values()), {"incorrect"})
        self.assertFalse(any(UNTIMED & set(stage) for stage in steps.values()))

    def test_count_preserving_corruption_without_an_answer_is_never_timed(self):
        for kind in ("payload", "geometry"):
            with self.subTest(corruption=kind):
                children, _, steps = gated_records(dict.fromkeys(STEPS, corrupted(kind)), answered=())
                self.assertEqual(children.timed(), [])
                self.assertEqual(set(statuses(steps).values()), {"unverified"})
                self.assertFalse(any(UNTIMED & set(stage) for stage in steps.values()))

    def test_only_steps_that_match_their_answer_are_timed(self):
        children, _, steps = gated_records({("staged", "b"): corrupted("payload")})
        [spec] = children.timed()
        self.assertEqual([cannot for *_, cannot in spec["forms"]["staged"]], [None, "gated before timing", None])
        self.assertEqual(statuses(steps), {("complete", "complete"): "timed", ("staged", "a"): "timed",
                                           ("staged", "b"): "incorrect", ("staged", "c"): "timed"})
        self.assertFalse(UNTIMED & set(steps["cugeo", "staged", "b"]))

    def test_a_stage_without_an_answer_holds_back_its_dependents(self):
        children, _, steps = gated_records(answered=[s for s in STEPS if s != ("staged", "b")])
        self.assertEqual(statuses(steps), {("complete", "complete"): "timed", ("staged", "a"): "timed",
                                           ("staged", "b"): "unverified", ("staged", "c"): "not run"})

    def assert_held_back(self, check, held):
        children, _, steps = gated_records(check=check, answered=[s for s in STEPS if s != ("staged", "b")])
        [spec] = children.timed()
        self.assertEqual([cannot is None for *_, cannot in spec["forms"]["staged"]], [True, False, False])
        self.assertEqual(statuses(steps), {("complete", "complete"): "timed", ("staged", "a"): "timed",
                                           ("staged", "b"): held, ("staged", "c"): "not run"})

    def test_a_check_refusal_holds_back_the_step_and_its_dependents(self):
        self.assert_held_back(("error", "b"), "unsupported")

    def test_a_check_timeout_holds_back_the_step_and_those_after_it(self):
        self.assert_held_back(("killed", "b"), "timeout")

    def test_a_missing_check_result_holds_back_the_step_and_its_dependents(self):
        self.assert_held_back(("silent", "b"), "not run")

    def test_every_engine_is_gated_and_dataframe_engines_have_one_form(self):
        children, records, steps = gated_records({("complete", "complete"): corrupted("geometry")},
                                                 engines=timing.ENGINES)
        for engine in timing.ENGINES:
            with self.subTest(engine=engine):
                self.assertEqual(steps[engine, "complete", "complete"]["status"], "incorrect")
                self.assertEqual({r["form"] for r in records if r["engine"] == engine}, set(timing.forms_of(engine)))
        self.assertEqual(children.timed("geopandas"), [])
        self.assertEqual(statuses(steps, "duckdb")["staged", "a"], "timed")

    def test_a_workflow_without_seeded_inputs_is_unavailable_in_every_cell(self):
        _, _, steps = gated_records(plan=dict(PLAN, unavailable="no seeded layer supplies table trips"),
                                    engines=timing.ENGINES)
        self.assertEqual({stage["status"] for stage in steps.values()}, {"unavailable"})


def corpus_records(workflows=("network",), engines=timing.ENGINES, scales=(10_000,)):
    """One all-timed record per corpus cell."""
    cells = timing.corpus_cells(workflows)
    return [{"workflow": w, "case": case, "scale": s, "form": f, "engine": e,
             "stages": [{"step": n, "status": "timed"} for n in steps[f]]}
            for w, (case, steps) in cells.items() for s in scales for e in engines for f in timing.forms_of(e)]


class Coverage(unittest.TestCase):
    def check(self, records, workflows=("network",), scales=(10_000,)):
        return timing.coverage(records, list(scales), timing.corpus_cells(workflows), timing.ENGINES)

    def test_every_corpus_cell_with_a_status_passes(self):
        self.assertEqual(self.check(corpus_records()), [])

    def test_an_omitted_cell_fails(self):
        records = [r for r in corpus_records() if (r["engine"], r["form"]) != ("duckdb", "staged")]
        self.assertEqual(self.check(records), ["no record of network at 10000, staged form, duckdb"])

    def test_an_omitted_scale_or_workflow_fails(self):
        problems = self.check(corpus_records(), ("network", "flood"), (10_000, 100_000))
        self.assertEqual(len(problems), 3 * 7)
        self.assertIn("no record of flood at 10000, complete form, geopandas", problems)
        self.assertIn("no record of network at 100000, staged form, cugeo", problems)

    def test_bogus_case_names_fail(self):
        records = [dict(r, case="bogus") for r in corpus_records()]
        problems = self.check(records)
        self.assertEqual(len(problems), len(records))
        self.assertTrue(all("case 'bogus', corpus case 'default'" in p for p in problems))

    def test_removed_stages_fail(self):
        records = corpus_records()
        for r in records:
            if r["form"] == "staged":
                r["stages"] = r["stages"][:1]
        problems = self.check(records)
        self.assertEqual(len(problems), 3)
        self.assertTrue(all("steps ['source'], corpus steps ['source', 'buffered'" in p for p in problems))

    def test_an_unknown_workflow_or_a_duplicate_record_fails(self):
        records = corpus_records() + [dict(corpus_records()[0], workflow="netwrok")] + corpus_records()[:1]
        self.assertEqual(self.check(records), [
            "2 records of network at 10000, complete form, sedona",
            "netwrok at 10000, complete form, sedona: workflow not in the corpus"])

    def test_a_step_without_a_known_status_fails(self):
        records = corpus_records()
        records[0]["stages"][0]["status"] = "ran"
        self.assertEqual(self.check(records), ["network at 10000, complete form, sedona: step complete has status 'ran'"])

    def test_the_coverage_command_fails_on_each_escape(self):
        removed = corpus_records()
        for r in removed:
            if r["form"] == "staged":
                r["stages"] = r["stages"][:1]
        cases = (("omitted cell", [r for r in corpus_records() if (r["engine"], r["form"]) != ("cugeo", "complete")],
                  "no record of network at 10000, complete form, cugeo"),
                 ("bogus case", [dict(r, case="bogus") for r in corpus_records()], "case 'bogus'"),
                 ("removed stages", removed, "corpus steps ['source', 'buffered'"))
        for name, records, expected in cases:
            with self.subTest(escape=name), tempfile.TemporaryDirectory() as scratch:
                path = Path(scratch) / "records.jsonl"
                path.write_text("".join(json.dumps(r) + "\n" for r in records))
                done = subprocess.run([sys.executable, str(ROOT / "tools/pilot_workflow_timing.py"), "coverage",
                                       str(path), "--scale", "10000", "--workflow", "network"],
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 1, done.stderr)
                self.assertIn(expected, done.stdout)


def stats(decodes=1, geometry_evictions=0, index_evictions=0, index_preparations=0):
    return SimpleNamespace(decodes=decodes, geometry_evictions=geometry_evictions,
                           index_evictions=index_evictions, index_preparations=index_preparations)


class Residency(unittest.TestCase):
    def test_a_first_decode_and_index_are_no_eviction(self):
        self.assertEqual(timing.residency_delta({}, {(1, "geom"): stats(index_preparations=1)}),
                         dict.fromkeys(timing.RESIDENCY, 0))

    def test_an_eviction_is_counted_where_it_happens(self):
        delta = timing.residency_delta({(1, "geom"): stats(index_preparations=1)},
                                       {(1, "geom"): stats(geometry_evictions=1)})
        self.assertEqual(delta, dict(dict.fromkeys(timing.RESIDENCY, 0), geometry_evictions=1))

    def test_a_decode_and_index_after_a_geometry_eviction_are_rebuilds(self):
        delta = timing.residency_delta({(1, "geom"): stats(geometry_evictions=1)},
                                       {(1, "geom"): stats(decodes=2, geometry_evictions=1, index_preparations=1)})
        self.assertEqual(delta, dict(dict.fromkeys(timing.RESIDENCY, 0), decodes_after_eviction=1,
                                     indexes_after_eviction=1))

    def test_an_index_prepared_after_an_index_eviction_is_a_rebuild(self):
        evicted = timing.residency_delta({(1, "geom"): stats(index_preparations=1)},
                                         {(1, "geom"): stats(index_evictions=1, index_preparations=1)})
        rebuilt = timing.residency_delta({(1, "geom"): stats(index_evictions=1, index_preparations=1)},
                                         {(1, "geom"): stats(index_evictions=1, index_preparations=2)})
        self.assertEqual((evicted["index_evictions"], rebuilt["indexes_after_eviction"]), (1, 1))

    def test_a_step_whose_run_rebuilt_after_an_eviction_is_flagged(self):
        quiet = dict.fromkeys(timing.RESIDENCY, 0)
        runs = [dict(quiet), dict(quiet, decodes_after_eviction=1)]
        row = timing.engine_row({"runs": [{"rows": 1, "seconds": 1.0, "residency": r} for r in runs]})
        self.assertEqual((row["residency"], row["eviction_rebuild"]), (runs, True))
        row = timing.engine_row({"runs": [{"rows": 1, "seconds": 1.0, "residency": quiet}]})
        self.assertFalse(row["eviction_rebuild"])
        self.assertNotIn("residency", timing.engine_row(outcome(1)))

    def test_the_complete_form_sums_its_queries_residency(self):
        quiet = dict.fromkeys(timing.RESIDENCY, 0)
        events = [{"form": "complete", "run": 0, "index": i, "step": "z", "rows": 1, "seconds": 1.0,
                   "residency": dict(quiet, geometry_evictions=1)} for i in range(2)]
        steps = timing.outcomes({"complete": [("z", "retained", "q", None), ("z", None, "q", None)]}, events)
        self.assertEqual(steps["complete", "complete"]["runs"][0]["residency"]["geometry_evictions"], 2)


class Dialects(unittest.TestCase):
    def test_duckdb_rewrites_the_postgis_spellings(self):
        sql = ("SELECT ST_Buffer(ST_GeomFromWKB(geometry, 0), 25.0, 'quad_segs=8') AS geom, ST_Union(g), "
               "ST_GeometryType(g) IN ('ST_Polygon'), GeometryType(g) FROM t")
        translated = timing.engine_sql("duckdb", "w", "s", sql)
        self.assertEqual(translated["sql"].split(" AS geom")[0],
                         "SELECT ST_Buffer(ST_GeomFromWKB(geometry), 25.0, 8)")
        self.assertIn("ST_Union_Agg(g)", translated["sql"])
        self.assertIn("WHEN 'POLYGON' THEN 'ST_Polygon'", translated["sql"])
        self.assertIn("ST_GeometryType(g)::VARCHAR FROM t", translated["sql"])
        self.assertEqual(len(translated["rules"]), 5)

    def test_a_missing_dialect_feature_is_unsupported(self):
        self.assertIn("cannot", timing.engine_sql("duckdb", "w", "s", "SELECT ST_DistanceSphere(a, b, 1.0)"))
        self.assertIn("cannot", timing.engine_sql("sedona", "w", "s", "SELECT ST_CollectionExtract(g, 3)"))

    def test_cugeo_runs_the_postgis_sql_as_written(self):
        self.assertEqual(timing.engine_sql("cugeo", "w", "s", "SELECT 1 -- x"), {"sql": "SELECT 1 -- x", "rules": []})


class Inputs(unittest.TestCase):
    def test_a_root_without_the_seeded_layers_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(ValueError, "parcels"):
                timing.check_inputs(Path(scratch), 10_000)


class Selection(unittest.TestCase):
    def test_an_unknown_workflow_or_engine_is_refused_before_any_output(self):
        for option, value in (("--workflow", "netwrok"), ("--engine", "postgres")):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as scratch:
                out = Path(scratch) / "out.jsonl"
                done = subprocess.run([sys.executable, str(ROOT / "tools/pilot_workflow_timing.py"),
                                       "--inputs", scratch, "--work", scratch, "--out", str(out),
                                       option, value], capture_output=True, text=True)
                self.assertEqual(done.returncode, 2)
                self.assertIn(value, done.stderr)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
