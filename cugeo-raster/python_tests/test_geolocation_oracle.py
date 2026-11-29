# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier independent analytical corpus and deliberate failure controls."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts import generate_geolocation_oracle as corpus
from scripts import geolocation_gdal


class GeolocationOracleTests(unittest.TestCase):
    def test_focused_runner_rejects_missing_and_empty_tests(self):
        for empty_file in (False, True):
            with self.subTest(empty_file=empty_file), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root/"tools").mkdir()
                (root/"python_tests").mkdir()
                runner = root/"tools/test-native.sh"
                shutil.copyfile(corpus.ROOT/"tools/test-native.sh", runner)
                if empty_file:
                    (root/"python_tests/test_geolocation_oracle.py").write_text("")
                result = subprocess.run(["bash", str(runner), "--geolocation-oracle"],
                    env={**os.environ, "PYTHON": sys.executable}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("empty test discovery", result.stderr)

    def test_regenerate_exact_pins_manifest_and_gdal_observations(self):
        print("geolocation oracle: "+json.dumps(corpus.run(check=True, gdal=True), sort_keys=True))

    def test_wrong_root_set_controls(self):
        def edit(name, field, value):
            return lambda cases: next(c for c in cases if c["id"] == name)["expected"].__setitem__(field, value)

        controls = {
            "altered root": edit("affine_identity", "points", [(0, 0)]),
            "missing fold branch": edit("two_roots", "points", [(corpus.F(1, 4), corpus.F(3, 4))]),
            "false rational absence": edit("two_roots", "kind", "absent"),
            "false irrational absence": edit("irrational_eighth", "kind", "absent"),
            "collapsed continuum": edit("constant", "kind", "finite"),
            "wrong continuum domain": edit("constant", "continua", [corpus.rectangle((0, 0, 0, 1))]),
            "wrong continuum equation": edit("hyperbola", "continua", [corpus.curve((1, 0, 0, -3))]),
            "out-of-domain root": edit("out_of_domain", "points", [(corpus.F(3, 2), corpus.F(1, 2))]),
            "missing flat interval": edit("plateau", "continua", []),
            "missing remote roots": edit("remote_overlap", "points", [(corpus.F(1, 2), corpus.F(1, 2))]),
            "missing isolated corner": edit("isolated_and_curve", "points", []),
            "missing source isolated corner": edit("source_isolated_curve", "points", []),
            "half-open coverage": edit("at_W", "outside_points", []),
        }
        def domain(cases):
            next(c for c in cases if c["id"] == "point_domain")["input"]["domain"] = (0, 0, 0, 0)
        def band(cases):
            next(c for c in cases if c["id"] == "at_W")["input"]["options"]["band"] = False
        def hole(cases):
            next(c for c in cases if c["id"] == "hole")["input"]["options"]["invalid"] = []
        def source_curve(cases):
            curve = next(c for c in cases if c["id"] == "source_isolated_curve")["expected"]["continua"][0]
            a, b, c, d = curve["coefficients"]
            curve["coefficients"] = (a+1, b, c, d)
        def source_exclusion(cases):
            next(c for c in cases if c["id"] == "source_isolated_curve")["expected"]["continua"][0]["excluded_points"] = [(0, 0)]
        controls.update({"restricted domain": domain, "omitted outer band": band, "filled hole": hole})
        controls.update({"wrong source curve": source_curve, "local source exclusion": source_exclusion})
        for label, mutate in controls.items():
            with self.subTest(control=label), tempfile.TemporaryDirectory() as temporary:
                records = corpus.cases()
                mutate(records)
                path = Path(temporary)/"inputs.json"
                path.write_text(corpus.dump(records))
                with self.assertRaises(ValueError):
                    corpus.verify(corpus.load(path))
        print(f"geolocation root-set controls rejected: {len(controls)}")

    def test_band_overextension_controls(self):
        count = 0
        for case in corpus.cases():
            if "band_limits" not in case["populations"]:
                continue
            inp = case["input"]
            options = inp["options"]
            center = corpus.F(1, 2) if options.get("center") else 0
            offset, step = options.get("offset", (0, 0)), options.get("step", (1, 1))
            if case["expected"]["kind"] == "absent":
                extra = tuple(o+s*(center+q) for o, s, q in zip(offset, step, inp["target"]))
            elif case["id"].startswith("band_interior_"):
                axis = 0 if len(inp["xaxis"]) > 2 else 1
                values = inp["xaxis"] if axis == 0 else inp["yaxis"]
                extra = list(case["expected"]["points"][0])
                extra[axis] = offset[axis]+step[axis]*(1+center+(inp["target"][axis]-values[1])/(values[2]-values[1]))
            else:
                continue
            with self.subTest(case=case["id"]), tempfile.TemporaryDirectory() as temporary:
                records = corpus.cases()
                wrong = next(c for c in records if c["id"] == case["id"])["expected"]
                wrong["kind"] = "finite"
                wrong["points"] = list(wrong["points"])+[tuple(extra)]
                path = Path(temporary)/"inputs.json"
                path.write_text(corpus.dump(records))
                with self.assertRaisesRegex(ValueError, case["id"]+": (classification|roots)"):
                    corpus.verify(corpus.load(path))
            count += 1
        self.assertGreater(count, 0)
        print(f"geolocation overextension controls rejected: {count}")

    def test_rectangle_union_midpoint_gaps(self):
        axes = (0, 1)
        for axis in axes:
            def box(low, high):
                domain = [0, 1, 0, 1]
                domain[2*axis:2*axis+2] = (low, high)
                return corpus.rectangle(tuple(domain))
            with self.subTest(axis=axis):
                self.assertTrue(corpus.rectangle_union_equal([box(0, 1), box(1, 3)], [box(0, 3)]))
                self.assertFalse(corpus.rectangle_union_equal([box(0, 1), box(2, 3)], [box(0, 3)]))
        print(f"geolocation midpoint-only gap controls rejected: {len(axes)}")

    def test_each_empty_population_fails(self):
        for pop in corpus.POPULATIONS:
            with self.subTest(population=pop), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary)/"inputs.json"
                path.write_text(corpus.dump([c for c in corpus.cases() if pop not in c["populations"]]))
                with self.assertRaisesRegex(ValueError, "empty population: "+pop):
                    corpus.verify(corpus.load(path))
        print(f"geolocation empty populations rejected: {len(corpus.POPULATIONS)}")

    def test_each_empty_classification_fails(self):
        kinds = ("finite", "absent", "continuum")
        for kind in kinds:
            with self.subTest(classification=kind), self.assertRaisesRegex(ValueError, "empty classification: "+kind):
                corpus.verify([c for c in corpus.cases() if c["expected"]["kind"] != kind])
        print(f"geolocation empty classifications rejected: {len(kinds)}")

    def test_each_empty_gdal_population_fails(self):
        observed = geolocation_gdal.observe(corpus.cases())["observations"]
        required = {(row["id"], row["direction"]) for row in observed}
        for pop in geolocation_gdal.POPULATIONS:
            with self.subTest(population=pop), self.assertRaisesRegex(ValueError, "empty GDAL population: "+pop):
                geolocation_gdal.validate_observations([row for row in observed if row["population"] != pop], required)
        print(f"geolocation empty GDAL populations rejected: {len(geolocation_gdal.POPULATIONS)}")

    def test_pins_and_manifest_fail_closed(self):
        def run_copy(mutate):
            with tempfile.TemporaryDirectory() as temporary:
                library = Path(temporary)/"raster"
                directory = library/"tests/data/geolocation"
                shutil.copytree(corpus.DEFAULT, directory)
                (library/"scripts").mkdir()
                for name in ("generate_geolocation_oracle.py", "geolocation_exact.py", "geolocation_gdal.py",
                             "fixture_manifest.py", "jpeg2000_evidence_identity.py"):
                    shutil.copyfile(corpus.ROOT/"scripts"/name, library/"scripts"/name)
                shutil.copyfile(corpus.ROOT/"LICENSE", library/"LICENSE")
                command = [sys.executable, "-m", "scripts.generate_geolocation_oracle", "--check"]
                before = subprocess.run(command, cwd=library, capture_output=True, text=True)
                self.assertEqual(before.returncode, 0, before.stderr)
                mutate(directory)
                after = subprocess.run(command, cwd=library, capture_output=True, text=True)
                self.assertEqual(after.returncode, 1, after.stderr)
                self.assertIn("Error", after.stderr)
        def pin(directory):
            path = directory/"roots.json"
            roots = corpus.load(path)
            roots["two_roots"]["points"] = roots["two_roots"]["points"][:1]
            path.write_text(corpus.dump(roots))
        def manifest(directory):
            path = directory/"SOURCE_MANIFEST.json"
            data = json.loads(path.read_text())
            data["fixtures"][0]["artifact"]["sha256"] = "0"*64
            path.write_text(json.dumps(data))
        def gdal_pin(directory):
            path = directory/"gdal.json"
            data = json.loads(path.read_text())
            data["observations"][0]["output"][0] += 1
            path.write_text(json.dumps(data))
        controls = (pin, manifest, gdal_pin, lambda d: (d/"roots.json").unlink(),
                    lambda d: (d/"inputs.json").write_text("[]"))
        for mutate in controls:
            with self.subTest(control=mutate):
                run_copy(mutate)
        print(f"geolocation pin/manifest controls rejected: {len(controls)}")


if __name__ == "__main__":
    unittest.main()
