# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public-boundary guarantees from suggested-output-contract.md.

Real coordinate owners execute every request. The fixture observes closed
domains and retained identity and injects provider failures unavailable through
normal finite inputs. Missing compiler, runtime or helper is a test error.
"""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def coordinate_include():
    import cugeo.raster
    installed = Path(cugeo.raster.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    directory = Path(sys.prefix) / "include" if installed else ROOT.parent / "cugeo-proj/include"
    if not (directory / "cugeo/proj/resolution.h").is_file():
        raise FileNotFoundError("coordinate SDK headers missing: " + str(directory))
    return directory


class GridBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cugeo.proj import native_library_path
        from cugeo.raster._ffi.library import _library_path
        cls.directory = tempfile.TemporaryDirectory(prefix="cugeo-grid-boundary-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.guard = Path(cls.directory.name)/"guard.so"
        cls.proj = native_library_path().resolve()
        cls.raster = _library_path().resolve()
        subprocess.run([*shlex.split(os.environ.get("CC","cc")),"-std=c11","-Wall",
                        "-Wextra","-Werror","-fPIC","-shared",
                        "-I"+str(coordinate_include()),
                        str(ROOT/"tests/grid_boundary.c"),"-ldl","-lm","-o",str(cls.guard)],
                       check=True,capture_output=True,text=True)

    def request(self, *, case="unequal", mode="observe", leg="", all_rows=False,
                bounds=False, ordinary=False, expected=2, pair=None, family="world", helper=None,
                alter=None):
        report = Path(self.directory.name)/"report.jsonl"
        report.unlink(missing_ok=True)
        env = dict(os.environ)
        for name in list(env):
            if name.startswith("CUGEO_GRID_"):
                del env[name]
        env.update(LD_PRELOAD=str(self.guard),CUGEO_PROJ_LIBRARY=str(self.proj),
                   CUGEO_RASTER_LIBRARY=str(self.raster),CUGEO_GRID_GUARD_REPORT=str(report),
                   CUGEO_GRID_GUARD_MODE=mode,CUGEO_GRID_GUARD_LEG=leg,
                   CUGEO_GRID_EXPECTED_CODE=str(expected),CUGEO_GRID_CASE=case,
                   CUGEO_GRID_FAMILY=family)
        if all_rows: env["CUGEO_GRID_GUARD_ALL"] = "1"
        if bounds: env["CUGEO_GRID_BOUNDS"] = "1"
        if ordinary: env["CUGEO_GRID_ORDINARY"] = "1"
        if helper: env["CUGEO_GRID_HELPER"] = helper
        if pair is not None: env["CUGEO_GRID_PAIR"] = json.dumps(pair)
        with subprocess.Popen([sys.executable,str(ROOT/"python_tests/grid_boundary_child.py")],
                              env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) as child:
            try:
                stdout, stderr = child.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
        self.assertEqual(child.returncode,0,stdout+stderr)
        result = json.loads(stdout)
        raw = report.read_text()
        if alter: raw = alter(raw, child.pid)
        records = [json.loads(line) for line in raw.splitlines()]
        if helper:
            self.assertEqual(len([e for e in records if e["event"] == "summary"]),
                             1 if helper == "idle" else 2, records)
        events = [event for event in records if event["pid"] == child.pid]
        summaries = [event for event in events if event["event"] == "summary"]
        self.assertEqual(len(summaries),1,events)
        summary = summaries[0]
        self.assertEqual(set(summary), {"event", "pid", "selections", "inverses",
            "wrong_inverse_source", "checked_points", "checked_lines", "uncovered_points",
            "uncovered_lines", "injected"})
        for key in set(summary) - {"event"}:
            self.assertIs(type(summary[key]), int, summary)
        # The contract retains one selected operation; its inverse never selects.
        if mode == "family_policy":
            self.assertLessEqual(summary["selections"],1,summary)
        else:
            self.assertEqual(summary["selections"],1,summary)
        self.assertEqual(summary["wrong_inverse_source"],0,summary)
        self.assertEqual(bool(summary["injected"]),mode != "observe",summary)
        if not bounds and mode not in ("forward_certificate","family_policy"):
            self.assertGreater(summary["inverses"],0,summary)
        if mode == "observe":
            domains = [e["bounds"] for e in events if e["event"] == "certificate"
                       and e["code"] == 0 and not e["inverse"]]
            required = result["required_source_domain"]
            self.assertTrue(any(a <= required[0] and b <= required[1] and
                                c >= required[2] and d >= required[3]
                                for a,b,c,d in domains),(required,domains))
            if not bounds:
                self.assertGreater(summary["checked_points"],0,summary)
                self.assertGreater(summary["checked_lines"],0,summary)
                self.assertEqual(summary["uncovered_points"],0,summary)
                self.assertEqual(summary["uncovered_lines"],0,summary)

    def test_closed_source_inverse_domains_and_retained_operation(self):
        for case in ("unequal","sheared-native","nonlinear-utm","right-two"):
            with self.subTest(case=case):
                self.request(case=case,expected=0)

    def test_inherited_preload_helper(self):
        self.request(expected=0, helper="idle")
        self.request(expected=0, helper="participant")

    def test_family_only_participant_reports_even_with_zero_counters(self):
        report = Path(self.directory.name)/"family-report.jsonl"
        report.unlink(missing_ok=True)
        env = dict(os.environ, LD_PRELOAD=str(self.guard), CUGEO_PROJ_LIBRARY=str(self.proj),
                   CUGEO_GRID_GUARD_REPORT=str(report), CUGEO_GRID_GUARD_MODE="observe")
        program = ("import ctypes as c; f=c.CDLL(None).cugeo_proj_crs_family; "
                   "f.argtypes=[c.c_void_p,c.c_size_t,c.c_size_t,c.c_void_p,c.c_void_p,c.c_void_p]; "
                   "f.restype=c.c_uint32; assert f(None,0,0,None,None,None) != 0")
        with subprocess.Popen([sys.executable, "-c", program], env=env) as child:
            try:
                self.assertEqual(child.wait(timeout=120), 0)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise
        events = [json.loads(line) for line in report.read_text().splitlines()]
        self.assertEqual(len(events), 1, events)
        self.assertEqual((events[0]["event"], events[0]["pid"], events[0]["selections"]),
                         ("summary", child.pid, 0))

    def test_invalid_observations_fail_closed(self):
        def changed(raw, pid, kind):
            events = [json.loads(line) for line in raw.splitlines()]
            summary = next(e for e in events if e["event"] == "summary" and e["pid"] == pid)
            if kind == "missing": events.remove(summary)
            elif kind == "duplicate": events.append(dict(summary))
            elif kind == "malformed": del summary["wrong_inverse_source"]
            elif kind == "invalid_json": return raw + "{\n"
            elif kind == "wrong_type": summary["inverses"] = "1"
            elif kind == "foreign_certificates":
                for event in events:
                    if event["event"] == "certificate" and event["pid"] == pid:
                        event["pid"] = pid + 1
            else: summary[kind] = 1
            return "\n".join(json.dumps(event) for event in events)

        for kind in ("missing", "duplicate", "malformed", "invalid_json", "wrong_type", "wrong_inverse_source",
                     "uncovered_points", "uncovered_lines", "foreign_certificates"):
            with self.subTest(kind=kind), self.assertRaises((AssertionError, KeyError, json.JSONDecodeError)):
                self.request(expected=0, alter=lambda raw, pid: changed(raw, pid, kind))

    def test_individual_certificate_failures_clear_the_grid(self):
        for mode in ("forward_certificate","inverse_certificate","border_certificate"):
            with self.subTest(mode=mode):
                self.request(mode=mode)

    def test_ordinary_allocation_requires_forward_inverse_and_border_certificates(self):
        for case in ("sheared-native", "nonlinear-utm"):
            for mode in ("forward_certificate", "inverse_certificate", "border_certificate"):
                with self.subTest(case=case, mode=mode):
                    self.request(case=case, mode=mode, ordinary=True)

    def test_projected_variants_and_geographic_axis_equivalence(self):
        for case in ("utm-feet-identity","web-feet-identity",
                     "crs84-to-4326","4326-to-crs84"):
            with self.subTest(case=case):
                self.request(case=case,expected=0)

    def test_family_policy_is_independent_of_execution_capability(self):
        for family in ("world","cylindrical"):
            for pair in (("EPSG:4326","EPSG:3857"),("EPSG:3857","EPSG:4326"),
                         ("EPSG:3857","EPSG:3857")):
                with self.subTest(family=family,pair=pair):
                    self.request(mode="family_policy",pair=pair,family=family)

    def test_one_and_all_failed_status_rows_on_each_mapping_leg(self):
        for leg in ("forward","inverse","border_inverse","border_forward"):
            for all_rows in (False,True):
                with self.subTest(leg=leg,all_rows=all_rows):
                    self.request(mode="status",leg=leg,all_rows=all_rows)

    def test_one_and_all_nonfinite_rows_on_each_mapping_leg(self):
        for leg in ("forward","inverse","border_inverse","border_forward"):
            for all_rows in (False,True):
                with self.subTest(leg=leg,all_rows=all_rows):
                    self.request(mode="nonfinite",leg=leg,all_rows=all_rows)

    def test_finite_world_rows_cannot_overflow_affine_recovery(self):
        self.request(case="affine-recovery",mode="recovery",leg="inverse")

    def test_bounds_closed_domain_and_whole_request_failures(self):
        self.request(bounds=True,expected=0)
        self.request(bounds=True,mode="forward_certificate")
        for mode in ("status","nonfinite"):
            for all_rows in (False,True):
                with self.subTest(mode=mode,all_rows=all_rows):
                    self.request(bounds=True,mode=mode,leg="forward",all_rows=all_rows)


if __name__ == "__main__":
    unittest.main()
