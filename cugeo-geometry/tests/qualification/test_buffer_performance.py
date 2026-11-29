# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of retained Buffer rounds and the sampler's command boundary."""

import contextlib
import copy
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import buffer_performance as buffer
from spatialbench_generalization import run


class BufferSampleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.next_round = 0
        self.identity = {"source": "test"}

    def round(self, values=None):
        number = self.next_round
        self.next_round += 1
        samples = []
        for index, value in enumerate([10] * 5 if values is None else values):
            err = self.root / f"round-{number}-sample-{index}.err"
            tsv = self.root / f"round-{number}-sample-{index}.tsv"
            err.write_text("profile\n")
            tsv.write_text("row\n")
            samples.append({"rc": 0, "profile_error": None, "e2e_ms": value,
                            "err": str(err), "tsv": str(tsv)})
        return {"identity": self.identity.copy(), "warmup": 1, "samples": samples}

    def test_duplicate_raw_evidence_refuses(self):
        first, second = self.round(), self.round()
        for rounds in ([first, first], [first, copy.deepcopy(first)]):
            with self.subTest(rounds=rounds), self.assertRaises(ValueError):
                buffer.summarize(rounds, self.identity, 5)
        second["samples"][0]["err"] = first["samples"][0]["err"]
        with self.assertRaises(ValueError):
            buffer.summarize([first, second], self.identity, 5)
        second = self.round()
        second["samples"][1]["tsv"] = second["samples"][0]["tsv"]
        with self.assertRaises(ValueError):
            buffer.summarize([first, second], self.identity, 5)
        self.assertTrue(buffer.summarize([first, self.round()], self.identity, 5)["stable"])

    def test_failed_missing_and_nonfinite_samples_refuse(self):
        changes = (lambda r: r["samples"].pop(),
                   lambda r: r["identity"].update(source="changed"),
                   lambda r: r.update(warmup=0),
                   lambda r: r["samples"][0].update(rc=5),
                   lambda r: r["samples"][0].update(profile_error="missing"),
                   lambda r: r["samples"][0].update(e2e_ms=True),
                   lambda r: r["samples"][0].update(e2e_ms=-1),
                   lambda r: r["samples"][0].update(e2e_ms=math.nan),
                   lambda r: r["samples"][0].update(e2e_ms=math.inf))
        for change in changes:
            record = self.round()
            change(record)
            with self.subTest(change=change), self.assertRaises(ValueError):
                buffer.validate_round(record, self.identity, 5)

    def test_exact_stability_boundaries_and_counts(self):
        result = buffer.summarize([self.round(), self.round([11] * 5)], self.identity, 5)
        self.assertEqual(result["median_ms"], 10.5)
        self.assertEqual(len(result["samples_ms"]), 10)
        for values, stable in (([98.5, 100, 100, 100, 101.5], True),
                               ([98.499, 100, 100, 100, 101.501], False),
                               ([9, 10, 10, 10, 11], True),
                               ([8.999, 10, 10, 10, 11.001], False)):
            with self.subTest(values=values):
                self.assertEqual(buffer.summarize([self.round(values), self.round(values)],
                                                  self.identity, 5)["stable"], stable)
        with self.assertRaises(ValueError):
            buffer.summarize([self.round()], self.identity, 5)
        with self.assertRaises(ValueError):
            buffer.validate_round(self.round([10] * 6), self.identity, 5)
        self.assertTrue(buffer.summarize([self.round([0] * 5), self.round([0] * 5)],
                                         self.identity, 5)["stable"])

    def test_repeat_twenty_requires_exact_count(self):
        self.assertTrue(buffer.summarize([self.round([10] * 20), self.round([10] * 20)],
                                         self.identity, 20)["stable"])
        for count in (5, 19, 21):
            with self.subTest(count=count), self.assertRaises(ValueError):
                buffer.validate_round(self.round([10] * count), self.identity, 20)


class BufferCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        source = self.root / "source"
        source.mkdir()
        self.marker = source / "tracked.txt"
        self.marker.write_text("clean\n")
        subprocess.run(["git", "init", "-q", str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "add", "tracked.txt"], check=True)
        subprocess.run(["git", "-C", str(source), "-c", "user.name=Fixture",
                        "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"], check=True)
        self.tool_source = self.root / "buffer_performance.py"
        self.tool_source.write_bytes(Path(buffer.__file__).read_bytes())
        for owner, name, value in ((run, "REPO", source / "cugeo-geometry"),
                                   (run, "DATA", run.DATA),
                                   (buffer, "__file__", str(self.tool_source))):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.data = self.root / "data"
        self.part = self.data / "sf1" / "building" / "building.1.parquet"
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(b"owned parquet fixture")
        self.sx = self.root / "cugeo-geometry-query"
        self.sx.write_bytes(b"owned executable fixture")
        self.native = self.root / "native" / "libcugeo_geometry_cudf.so"
        self.native.parent.mkdir()
        self.native.write_bytes(b"owned native fixture")
        self.native_identity = self.native.parent / "cugeo-geometry-cudf-build-identity.json"
        self.native_identity.write_text('{"source": "fixture"}\n')
        self.common = ["--case", "nv-fn-buffer-building-parent", "--scale", "sf1",
                       "--data", str(self.data), "--sx", str(self.sx), "--native", str(self.native)]
        self.identity_file = self.root / "identity.json"
        self.assertEqual(self.cli("identity", "--out", str(self.identity_file)), 0)
        self.identity = json.loads(self.identity_file.read_text())

    def cli(self, command, *args):
        with mock.patch.object(sys, "argv", ["buffer_performance.py", command, *self.common, *args]), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                buffer.main()
            except SystemExit as error:
                return error.code
        return 0

    def rounds(self):
        paths = []
        for number in (1, 2):
            samples = []
            for index in range(5):
                err = self.root / f"round-{number}-{index}.err"
                tsv = self.root / f"round-{number}-{index}.tsv"
                err.write_text("profile\n")
                tsv.write_text("row\n")
                samples.append({"rc": 0, "profile_error": None, "e2e_ms": 10,
                                "err": str(err), "tsv": str(tsv)})
            path = self.root / f"round-{number}.json"
            path.write_text(json.dumps({"identity": self.identity, "warmup": 1, "samples": samples}))
            paths.append(path)
        return paths

    def report(self, rounds, name):
        return self.cli("summarize", "--identity", str(self.identity_file),
                        "--rounds", *(str(path) for path in rounds),
                        "--out", str(self.root / f"{name}.json"))

    def test_identity_failures_and_exact_restoration(self):
        rounds = self.rounds()
        self.assertEqual(self.report(rounds, "original"), 0)
        self.assertEqual(self.cli("identity", "--out", str(self.root / "valid-identity.json")), 0)
        for path, altered in ((self.part, b"changed input"),
                              (self.sx, b"changed binary"),
                              (self.native, b"changed native"),
                              (self.native_identity, b"changed native identity"),
                              (self.tool_source, b"changed tool source"),
                              (self.marker, b"dirty source tree")):
            original = path.read_bytes()
            path.write_bytes(altered)
            with self.subTest(path=path):
                self.assertEqual(self.report(rounds, f"reject-{path.name}"), 1)
            path.write_bytes(original)
            self.assertEqual(self.report(rounds, f"restore-{path.name}"), 0)
        original = self.part.read_bytes()
        self.part.unlink()
        self.assertEqual(self.report(rounds, "missing-part"), 1)
        self.assertEqual(self.cli("identity", "--out", str(self.root / "missing-identity.json")), 1)
        self.part.write_bytes(original)
        self.assertEqual(self.report(rounds, "restored-part"), 0)
        self.assertEqual(self.cli("identity", "--out", str(self.root / "restored-identity-part.json")), 0)
        extra = self.part.with_name("building.2.parquet")
        extra.write_bytes(b"unexpected partition")
        self.assertEqual(self.report(rounds, "extra-part"), 1)
        self.assertEqual(self.cli("identity", "--out", str(self.root / "extra-identity.json")), 1)
        extra.unlink()
        self.assertEqual(self.report(rounds, "removed-extra"), 0)
        self.assertEqual(self.cli("identity", "--out", str(self.root / "removed-extra-identity.json")), 0)
        saved = self.identity_file.read_bytes()
        self.identity_file.write_text('{"wrong": true}')
        self.assertEqual(self.report(rounds, "wrong-identity"), 1)
        self.identity_file.write_bytes(saved)
        self.assertEqual(self.report(rounds, "restored-identity"), 0)

    def test_round_path_alias_copy_and_restoration(self):
        first, second = self.rounds()
        alias = self.root / "round-alias.json"
        alias.symlink_to(first)
        copied = self.root / "round-copy.json"
        copied.write_bytes(first.read_bytes())
        for rounds, name in (((first, first), "same"), ((first, alias), "alias"),
                             ((first, copied), "copy")):
            with self.subTest(name=name):
                self.assertEqual(self.report(rounds, name), 1)
        for kind in ("err", "tsv"):
            path = Path(json.loads(first.read_text())["samples"][0][kind])
            original = path.read_bytes()
            path.unlink()
            with self.subTest(missing=kind):
                self.assertEqual(self.report((first, second), f"missing-{kind}"), 1)
            path.write_bytes(original)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(self.report((first, second), f"restored-{kind}"), 0)
        self.assertEqual(self.report((first, second), "restored-rounds"), 0)

    def test_a_scope_that_cannot_be_created_ends_the_sample_with_its_message(self):
        error = io.StringIO()
        argv = ["buffer_performance.py", "sample", *self.common, "--identity", str(self.identity_file),
                "--out", str(self.root / "no-scope")]
        failure = run.ScopeFailure("the host-memory scope could not be created")
        with mock.patch.object(sys, "argv", argv), mock.patch.object(run, "run_engine", side_effect=failure), \
                contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as stop:
            buffer.main()
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("the host-memory scope could not be created", error.getvalue())

    def test_repeat_twenty_excludes_warmup_at_process_boundary(self):
        seen = []

        def process(case, scale, out, timeout, sx, env, attempt):
            value = 999 if not seen else 10
            seen.append(value)
            err, tsv = out / f"{attempt}.err", out / f"{attempt}.tsv"
            err.write_text(json.dumps({"cugeo_geometry_cudf_query_profile": 1, "stage": "end_to_end",
                                       "elapsed_ms": value}) + "\n")
            tsv.write_text("row\n")
            return {"rc": 0, "profile_error": None, "e2e_ms": value,
                    "err": str(err), "tsv": str(tsv)}

        for repeat in (5, 20):
            seen.clear()
            output = self.root / f"repeat{repeat}"
            options = () if repeat == 5 else ("--repeat", "20")
            with mock.patch.object(run, "run_engine", side_effect=process):
                self.assertEqual(self.cli("sample", *options, "--identity",
                                          str(self.identity_file), "--out", str(output)), 0)
            record = json.loads((output / "round.json").read_text())
            self.assertEqual(len(seen), repeat + 1)
            self.assertEqual(json.loads((output / "sample-0.json").read_text())["e2e_ms"], 999)
            self.assertEqual([s["e2e_ms"] for s in record["samples"]], [10] * repeat)
            self.assertEqual(record["warmup"], 1)
        for count in (0, 6):
            self.assertEqual(self.cli("sample", "--repeat", str(count), "--identity",
                                      str(self.identity_file), "--out", str(self.root / f"bad-{count}")), 2)
