# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier encoded geometry oracle, independent IEEE controls and mutations."""

from copy import deepcopy
from fractions import Fraction as F
import json
import math
import re
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import generate_geolocation_encoded as corpus
from scripts import generate_geolocation_oracle as source
from scripts import geolocation_bounds as bounds
from scripts import geolocation_search as search
from scripts import geolocation_completion as completion


class EncodedGeolocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(source.load(corpus.DEFAULT/"cases.json"))

    def case(self, name, dtype="f64"):
        return deepcopy(next(c for c in self.records if c["id"] == name+"/"+dtype))

    def test_regeneration_and_original_pins(self):
        print("encoded geolocation: "+json.dumps(corpus.run(check=True), sort_keys=True))
        source.run(check=True)

    def test_native_projection_membership(self):
        projection, populations = corpus.native_projection(self.records)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"cells.rs").read_text())
        descriptors = [c for c in self.records if c["scope"] == "descriptor"]
        self.assertEqual(populations["cases"], len(descriptors))
        for case in self.records:
            self.assertEqual(projection.count('id: '+json.dumps(case["id"])+','), int(case["scope"] == "descriptor"))
        for records in ([], self.records[:-1], self.records+[self.records[0]]):
            with self.assertRaises(ValueError):
                corpus.native_projection(records)
        wrong = deepcopy(self.records)
        raw = list(wrong[0]["input"]["x"]["bits"])
        raw[0] = corpus.bits(17, wrong[0]["input"]["x"]["dtype"])
        wrong[0]["input"]["x"]["bits"] = raw
        with self.assertRaises(ValueError):
            corpus.native_projection(wrong)
        print("native projection populations: "+json.dumps(populations, sort_keys=True))

    def test_search_projection_and_fail_closed_populations(self):
        projection, population = search.projection(self.records, corpus)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"search.rs").read_text())
        for case in self.records:
            self.assertEqual(projection.count('id: '+json.dumps(case["id"])+','),
                             int(case["scope"] == "descriptor"), case["id"])
        for records in ([], self.records[:-1], self.records+[self.records[0]]):
            with self.assertRaises(ValueError):
                search.projection(records, corpus)
        for tag in ("Absent", "Unique", "Ambiguous", "Unresolved", "nonlinear", "spent",
                    "uncertain_first", "uncertain_then_pair"):
            records = deepcopy(self.records)
            for c in records:
                if c["expected"]["classification"].title() == tag or c["source"].startswith("search_"+tag):
                    c["scope"] = "mathematical-only"
            known = [{k:v for k,v in c.items() if k != "expected"} for c in records]
            with self.subTest(population=tag), patch.object(corpus, "inputs", return_value=known):
                with self.assertRaisesRegex(ValueError, "empty search population: "+re.escape(tag)+"$"):
                    search.projection(records, corpus)
        print("search populations: "+json.dumps(population, sort_keys=True))

    def test_completion_projection_and_fail_closed_populations(self):
        projection, population = completion.projection(self.records, corpus)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"completion.rs").read_text())
        for case in self.records:
            self.assertEqual(projection.count('id: '+json.dumps(case["id"])+','),
                             2*int(case["scope"] == "descriptor"), case["id"])
        for records in ([], self.records[:-1], self.records+[self.records[0]]):
            with self.assertRaises(ValueError):
                completion.projection(records, corpus)
        for tag in ("Sample", "Absent", "Outside", "Ambiguous", "Unresolved", "required"):
            records = deepcopy(self.records)
            for case in records:
                expected = case["expected"]
                kind = ("Unresolved" if expected["exact"]["continua"] else
                        ("Outside" if expected["exact"]["outside_points"] else "Sample")
                        if expected["classification"] == "unique" else expected["classification"].title())
                if kind == tag or tag == "required" and case["source"].startswith("completion_"):
                    case["scope"] = "mathematical-only"
            known = [{k:v for k,v in c.items() if k != "expected"} for c in records]
            with self.subTest(population=tag), patch.object(corpus,"inputs",return_value=known):
                with self.assertRaisesRegex(ValueError,"empty completion population: "+tag+"$"):
                    completion.projection(records,corpus)
        print("completion populations: "+json.dumps(population,sort_keys=True))

    def test_affine_projection_membership_and_controls(self):
        projection, populations = corpus.affine_projection(self.records)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"affine.rs").read_text())
        membership = list(corpus.affine_cells(self.records))
        self.assertEqual(populations["cells"], len(membership))
        self.assertEqual(len({(c["id"], i) for c, i, _, _ in membership}), len(membership))
        tags = {}
        for c, _, _, points in membership:
            inp = c["input"]
            dtype = "mixed" if inp["x"]["dtype"] != inp["y"]["dtype"] else inp["x"]["dtype"]
            kind = "finite" if points else "absent"
            underflow = any(0 < abs(corpus.decode(q)) < F(2)**-1022 for q in inp["target"])
            labels = [kind, "underflow"] if underflow else [kind, "completed/"+kind, dtype+"/"+kind, inp["form"]+"/"+kind]
            tags.setdefault(c["id"], set()).update(labels)
        for pop in populations.keys()-{"cells", "underflow"}:
            records = deepcopy(self.records)
            for c in records:
                if pop in tags.get(c["id"], set()):
                    c["scope"] = "mathematical-only"
            known = [{k: v for k, v in c.items() if k != "expected"} for c in records]
            with self.subTest(population=pop), patch.object(corpus, "inputs", return_value=known):
                with self.assertRaisesRegex(ValueError, "empty affine population:"):
                    corpus.affine_projection(records)
        for records in ([], self.records[:-1], self.records+[self.records[0]]):
            with self.assertRaises(ValueError):
                corpus.affine_projection(records)
        wrong = deepcopy(self.records)
        c = next(c for c in wrong if c["id"] in tags)
        raw = list(c["input"]["x"]["bits"])
        raw[0] = corpus.bits(17, c["input"]["x"]["dtype"])
        c["input"]["x"]["bits"] = raw
        with self.assertRaises(ValueError):
            corpus.affine_projection(wrong)
        print("affine projection populations: "+json.dumps(populations, sort_keys=True))

    def test_bounds_projection_and_population_controls(self):
        projection, population = bounds.projection(self.records, corpus)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"bounds.rs").read_text())
        for case in self.records:
            self.assertEqual(projection.count('id: '+json.dumps(case["id"])+','),
                             int(case["scope"] == "descriptor"))
        for records in ([], self.records[:-1], self.records+[self.records[0]]):
            with self.assertRaises(ValueError):
                bounds.projection(records, corpus)
        for name in bounds.POPULATIONS:
            if name in ("candidate", "miss"):
                queries = bounds.queries
                def dropped(*args):
                    return [(q, k) for q, k in queries(*args) if k.lower() != name]
                with self.subTest(population=name), patch.object(bounds, "queries", side_effect=dropped):
                    with self.assertRaisesRegex(ValueError, "empty bounds population: "+name+"$"):
                        bounds.projection(self.records, corpus)
                continue
            records = deepcopy(self.records)
            for case in records:
                inp = case["input"]
                if case["scope"] == "descriptor" and name in {
                    inp["form"], "mixed" if inp["x"]["dtype"] != inp["y"]["dtype"] else inp["x"]["dtype"],
                    *(kind for _, _, kind in corpus.native_cells(case))}:
                    case["scope"] = "mathematical-only"
            known = [{k: v for k, v in c.items() if k != "expected"} for c in records]
            with self.subTest(population=name), patch.object(corpus, "inputs", return_value=known):
                with self.assertRaisesRegex(ValueError, "(?m)^empty bounds population: "+re.escape(name)+"$"):
                    bounds.projection(records, corpus)
        print("bounds populations: "+json.dumps(population, sort_keys=True))

    def test_native_population_scope_deletions_fail_closed(self):
        _, populations = corpus.native_projection(self.records)
        def tags(case):
            inp = case["input"]
            return {inp["form"], "mixed" if inp["x"]["dtype"] != inp["y"]["dtype"] else inp["x"]["dtype"],
                    *(kind for _, _, kind in corpus.native_cells(case))}
        for name in populations.keys()-{"cases"}:
            records = deepcopy(self.records)
            for case in records:
                if case["scope"] == "descriptor" and name in tags(case):
                    case["scope"] = "mathematical-only"
            known = [{k: v for k, v in c.items() if k != "expected"} for c in records]
            # Scope edits are producer inputs, so provenance validation remains active.
            with self.subTest(population=name), patch.object(corpus, "inputs", return_value=known):
                with self.assertRaisesRegex(ValueError, "empty native population:"):
                    corpus.native_projection(records)
        print(f"native scope-deletion populations rejected: {len(populations)-1}")

    def test_rounding_witness_projection_and_controls(self):
        records = corpus.rounding_witnesses()
        projection, population = corpus.rounding_projection(records)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"affine_witnesses.rs").read_text())
        for inputs in ([], records[:-1], records+[records[0]]):
            with self.assertRaises(ValueError):
                corpus.rounding_projection(inputs)
        wrong = deepcopy(records)
        wrong[0]["query"][0] = corpus.bits(1)
        with self.assertRaisesRegex(ValueError, "input differs"):
            corpus.rounding_projection(wrong)
        facts = []
        for c in records:
            nodes = [[corpus.decode(v) for v in p] for p in c["nodes"]]
            _, b, c_vector, _ = corpus.exact.coefficients(nodes)
            det = corpus.exact.cross(b, c_vector)
            root = corpus.exact.solve_cell(nodes, list(map(corpus.decode, c["query"])), (0, 2, 0, 2))["points"][0]
            for value in [p.a*abs(det) for p in root]+[abs(det)]:
                self.assertNotEqual(F(float(value)), value)
            facts.append((c, {"positive_det" if det > 0 else "negative_det",
                              "lower_miss_0" if root[0] != F(1, 2) else "lower_miss_1"}))
        for tag in ("positive_det", "negative_det", "lower_miss_0", "lower_miss_1"):
            remaining = [c for c, tags in facts if tag not in tags]
            with self.subTest(population=tag), patch.object(corpus, "rounding_witnesses", return_value=remaining):
                with self.assertRaisesRegex(ValueError, "empty rounding population:"):
                    corpus.rounding_projection()
        print("analytical rounding witness populations: "+json.dumps(population, sort_keys=True))

    def test_recovery_projection_and_eligible_folds(self):
        recovery = corpus.recovery
        records = recovery.witnesses(corpus, self.records)
        projection, population = recovery.projection(corpus, self.records, records)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"recovery.rs").read_text())
        for inputs in ([], records[:-1], records+[records[0]]):
            with self.assertRaises(ValueError):
                recovery.projection(corpus, self.records, inputs)
        wrong = deepcopy(records)
        wrong[0]["query"][0] = corpus.bits(17)
        with self.assertRaisesRegex(ValueError, "input differs"):
            recovery.projection(corpus, self.records, wrong)
        tagged = [(c, recovery.facts(corpus, c)[3]) for c in records]
        for tag in recovery.POPULATIONS:
            remaining = [c for c,tags in tagged if tag not in tags]
            with self.subTest(population=tag), patch.object(recovery, "witnesses", return_value=remaining):
                with self.assertRaisesRegex(ValueError, "empty recovery populations: ") as raised:
                    recovery.projection(corpus, self.records)
                if tag in recovery.LINEAR_POPULATIONS:
                    self.assertIn(tag, str(raised.exception).removeprefix("empty recovery populations: ").split(", "))
        eligible = [c for c in records if "eligible_fold" in recovery.facts(corpus, c)[3]]
        self.assertTrue(eligible)
        for c in eligible:
            encoded = next(r for r in self.records if r["id"] == c["descriptor"])
            self.assertEqual(encoded["scope"], "descriptor")
            self.assertFalse(encoded["expected"]["hole_cells"])
            kind, points, _, _ = recovery.facts(corpus, c)
            self.assertEqual(kind, "Finite")
            self.assertEqual(len(points), 2)
            # These maps encode a weighted sum and product, independently of elimination.
            qx, qy = map(corpus.decode, c["query"])
            weight = corpus.decode(c["nodes"][2][0])
            for u,v in points:
                self.assertEqual(u+weight*v, qx)
                self.assertEqual(u*v, qy)
        linear = [c for c in records if c["descriptor"].startswith("linear_")]
        self.assertTrue(linear)
        for c in linear:
            nodes = [[corpus.decode(v) for v in p] for p in c["nodes"]]
            query = list(map(corpus.decode, c["query"]))
            co = corpus.exact.coefficients(nodes)
            self.assertTrue(any(co[3]))
            self.assertEqual(corpus.exact.polys(co, query)[0][0], 0)
            for p in recovery.facts(corpus, c)[1]:
                self.assertEqual(corpus.exact.evaluate(co, *p), tuple(query))
        print("recovery populations: "+json.dumps(population, sort_keys=True))

    def test_linear_failure_control_roots_from_decoded_equations(self):
        linear = [(0,0),(1,0),(0,1),(2,1)]
        cases = [([(x*F(2)**e,y*F(2)**e) for x,y in linear], [F(2)**e,F(2)**(e-1)],
                  [F(2,3),F(1,2)]) for e in (400,-400)]
        cases.append(([(0,0),(F(2)**40,0),(0,1),(F(2)**40,1)], [F(2)**-1000,F(1,2)],
                      [F(2)**-1040,F(1,2)]))
        for nodes,query,expected in cases:
            nodes = [[corpus.decode(corpus.bits(v)) for v in p] for p in nodes]
            query = [corpus.decode(corpus.bits(v)) for v in query]
            co = corpus.exact.coefficients(nodes)
            a,b,_ = corpus.exact.polys(co,query)[0]
            self.assertEqual(a,0)
            self.assertNotEqual(b,0)
            self.assertEqual(corpus.exact.evaluate(co,*expected),tuple(query))
            points = corpus.exact.solve_cell(nodes,query,(0,2,0,2))["points"]
            self.assertTrue(corpus.exact.same_points(points,[expected]))

    def test_empty_holes_preserve_oracle_holes_and_project_empty(self):
        compared = 0
        for case in self.records:
            if case["scope"] != "descriptor":
                continue
            cells = {index: kind for index, _, kind in corpus.native_cells(case)}
            for index in case["expected"]["hole_cells"]:
                d = corpus.registered_domain(case["input"], index)
                empty = d[0] > d[1] or d[2] > d[3]
                self.assertEqual(cells[index], "Empty" if empty else "Hole")
                compared += empty
        self.assertGreater(compared, 0)
        print(f"oracle holes with independently empty domains: {compared}")

    def test_quadratic_projection_membership_and_controls(self):
        records = corpus.quadratic_witnesses()
        projection, population = corpus.quadratic_projection(records)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"quadratic.rs").read_text())
        fixture = next(f for f in source.load(corpus.DEFAULT/"manifest.json")["fixtures"]
                       if f["id"] == "geolocation-quadratic-arithmetic")
        self.assertEqual(fixture["structure"]["width"], len(records))
        self.assertEqual(fixture["structure"]["metadata"]["native_population"], population)
        self.assertNotIn("populations", fixture["structure"]["metadata"])
        for invalid in ([], records[:-1], records+[records[0]]):
            with self.assertRaises(ValueError):
                corpus.quadratic_projection(invalid)
        wrong = deepcopy(records)
        wrong[0]["nodes"][0][0] = corpus.bits(17)
        with self.assertRaisesRegex(ValueError, "input differs"):
            corpus.quadratic_projection(wrong)
        for tag in ("Zero", "Constant", "Linear", "Repeated", "Absent", "Distinct", "positive_a", "negative_a",
                    "rational", "irrational", "exhausted_work", "touching_brackets", "opposite_sign_roots",
                    "distinct_negative_a", "refinement_failure"):
            remaining = []
            for c in records:
                nodes = [[corpus.decode(v) for v in p] for p in c["nodes"]]
                a, b, d = [-v for v in corpus.exact.polys(corpus.exact.coefficients(nodes),
                                 list(map(corpus.decode, c["query"])))[0]]
                disc = b*b-4*a*d
                kind = ("Linear" if b else "Constant" if d else "Zero") if not a else (
                        "Absent" if disc < 0 else "Repeated" if disc == 0 else "Distinct")
                roots = corpus.exact.quadratic((a, b, d)) if kind == "Distinct" else []
                tags = {kind, "positive_a" if a > 0 else "negative_a" if a < 0 else "degenerate"}
                if roots:
                    tags.add("irrational" if any(r.b for r in roots) else "rational")
                    if a < 0:
                        tags.add("distinct_negative_a")
                    if min(roots) < 0 < max(roots):
                        tags.add("opposite_sign_roots")
                if c["exhaust"]:
                    tags.add("exhausted_work")
                if c.get("refinement_failure"):
                    tags.add("refinement_failure")
                if roots:
                    tight = [corpus.bracket(r) for r in sorted(roots)]
                    if corpus.decode(tight[0][1]) >= corpus.decode(tight[1][0]):
                        tags.add("touching_brackets")
                if tag not in tags:
                    remaining.append(c)
            with self.subTest(population=tag), patch.object(corpus, "quadratic_witnesses", return_value=remaining):
                with self.assertRaisesRegex(ValueError, "empty quadratic population:"):
                    corpus.quadratic_projection()
        print("mathematical-only quadratic populations: "+json.dumps(population, sort_keys=True))

    def test_linear_projection_populations_inputs_and_metadata(self):
        records = corpus.linear_witnesses()
        projection, population = corpus.linear_projection(records)
        self.assertEqual(corpus.RUST_HEADER + projection, (corpus.DEFAULT/"linear.rs").read_text())
        fixture = next(f for f in source.load(corpus.DEFAULT/"manifest.json")["fixtures"]
                       if f["id"] == "geolocation-quadratic-linear-forms")
        self.assertEqual(fixture["structure"]["width"], len(records))
        self.assertEqual(fixture["structure"]["metadata"], {
            "sample_bits_meaning": "UTF-8 code unit", "scope": "mathematical-only quadratic linear forms",
            "native_population": population})
        for invalid in ([], records[:-1], records+[records[0]], [dict(records[0], id="unknown")]):
            with self.assertRaises(ValueError):
                corpus.linear_projection(invalid)
        for field in ("alpha", "beta", "query"):
            wrong = deepcopy(records)
            wrong[0][field] = [corpus.bits(17)]*(2 if field == "query" else 1)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "input differs"):
                corpus.linear_projection(wrong)
        tags = {c["id"]: corpus.linear_facts(c)[1] for c in records}
        for tag in corpus.LINEAR_POPULATIONS:
            remaining = [c for c in records if tag not in tags[c["id"]]]
            with self.subTest(population=tag), patch.object(corpus, "linear_witnesses", return_value=remaining):
                with self.assertRaisesRegex(ValueError, "empty linear (population|witnesses)"):
                    corpus.linear_projection()
        for base, tag in (("overlapping-brackets", "coefficient_rounding_loss"),
                          ("geographic-decimal", "wide_geographic_form")):
            remaining = [c for c in records if not c["id"].startswith(base+"/")]
            with patch.object(corpus, "linear_witnesses", return_value=remaining):
                with self.assertRaisesRegex(ValueError, "empty linear population: "+tag):
                    corpus.linear_projection()
            witness = next(c for c in records if tag in tags[c["id"]])
            for invalid in ([c for c in records if c["id"] != witness["id"]], records+[witness]):
                with self.subTest(population=tag), self.assertRaises(ValueError):
                    corpus.linear_projection(invalid)
            wrong = deepcopy(records)
            next(c for c in wrong if c["id"] == witness["id"])["alpha"] = [corpus.bits(17)]
            with self.assertRaisesRegex(ValueError, "input differs"):
                corpus.linear_projection(wrong)
        failures = corpus.linear_failures()
        self.assertEqual(population["typed_failure_cases"], len(failures))
        for invalid in ([], failures[:-1], failures+[failures[0]]):
            with self.assertRaises(ValueError):
                corpus.linear_failure_projection(invalid)
        wrong = deepcopy(failures)
        wrong[0]["beta"] = corpus.bits(1)
        with self.assertRaisesRegex(ValueError, "input differs"):
            corpus.linear_failure_projection(wrong)
        print("mathematical-only linear populations: "+json.dumps(population, sort_keys=True))

    def test_domain_brackets_by_independent_float_adjacency(self):
        values = [v for c in self.records if c["scope"] == "descriptor"
                  for j in range(c["input"]["node_shape"][0]-1)
                  for i in range(c["input"]["node_shape"][1]-1)
                  for v in corpus.registered_domain(c["input"], (i, j))]
        self.assertTrue(values)
        for value in [*values, F(1, 3), F(2, 3)]:
            lo, hi = [struct.unpack(">d", bytes.fromhex(v))[0] for v in corpus.bracket(value)]
            self.assertLessEqual(F(lo), value)
            self.assertLessEqual(value, F(hi))
            if lo != hi:
                self.assertEqual(math.nextafter(lo, math.inf), hi)
        print(f"independent directed domain endpoints: {len(values)}; rational edge witnesses: 2")

    def test_independent_ieee_and_rounding_controls(self):
        for dtype, fmt, one_fifth in (("f32", ">f", "3e4ccccd"), ("f64", ">d", "3fc999999999999a")):
            self.assertEqual(corpus.bits(F(1, 5), dtype), one_fifth)
            for raw in (one_fifth, corpus.bits(0, dtype), corpus.bits(-3, dtype),
                        "00000001" if dtype == "f32" else "0000000000000001"):
                self.assertEqual(corpus.decode(raw, dtype), F(struct.unpack(fmt, bytes.fromhex(raw))[0]))
            self.assertEqual(corpus.decode("80000000" if dtype == "f32" else "8000000000000000", dtype), 0)
        self.assertEqual(corpus.bits(1+F(1, 2**24)+F(1, 2**80), "f32"), "3f800001")
        self.assertEqual(corpus.bits(1+F(1, 2**24), "f32"), "3f800000")
        self.assertEqual(corpus.bits(F(1, 2**150), "f32"), "00000000")
        self.assertEqual(corpus.bits(3*F(1, 2**150), "f32"), "00000002")
        self.assertEqual(corpus.bits(F(1, 2**1074)), "0000000000000001")
        for value, dtype in ((F(2)**128, "f32"), (F(2)**1024, "f64")):
            with self.assertRaisesRegex(ValueError, "generator IEEE overflow"):
                corpus.bits(value, dtype)

    def test_closed_form_changed_root_and_discriminant(self):
        for dtype in corpus.FORMATS:
            bbox = self.case("bbox_false_positive", dtype)["input"]
            self.assertNotEqual(corpus.decode(bbox["x"]["bits"][-1], dtype), F(1, 5))
            self.assertNotEqual(corpus.decode(bbox["target"][0]), F(9, 10))
            case = self.case("non_dyadic_affine", dtype)
            inp = case["input"]
            expected = F.from_float(1/7)/corpus.decode(inp["x"]["bits"][1], dtype)
            self.assertNotEqual(expected, F(5, 7))
            self.assertTrue(source.exact.same_points(case["expected"]["exact"]["points"], [(expected, F(1, 2))]))
            self.assertEqual(inp["target"][0], "3fc2492492492492")
        self.assertEqual(self.case("rounded_fold", "f32")["expected"]["classification"], "unique")
        fold = self.case("rounded_fold")["expected"]["exact"]
        d = F(1, 2**25+1)
        roots = [(source.exact.Q(F(1, 2), F(-1, 2), d), source.exact.Q(F(1, 2), F(1, 2), d)),
                 (source.exact.Q(F(1, 2), F(1, 2), d), source.exact.Q(F(1, 2), F(-1, 2), d))]
        self.assertTrue(source.exact.same_points(fold["points"], roots))
        for name in ("registration_below", "registration_above"):
            case = self.case(name)
            adjacent = F(math.nextafter(1., -math.inf if name.endswith("below") else math.inf))
            self.assertTrue(source.exact.same_points(case["expected"]["exact"]["points"], [(0, adjacent)]))

    def test_brackets_are_tight_by_independent_float_adjacency(self):
        count = 0
        for case in self.records:
            for point, bounds in zip(case["expected"]["exact"]["points"], case["expected"]["exact"]["brackets"]):
                for value, (lo, hi) in zip(point, bounds):
                    a, b = [struct.unpack(">d", bytes.fromhex(v))[0] for v in (lo, hi)]
                    self.assertLessEqual(F(a), value)
                    self.assertLessEqual(value, F(b))
                    if a == b:
                        self.assertEqual(value, F(a))
                    else:
                        self.assertEqual(math.nextafter(a, math.inf), b)
                        self.assertNotEqual(value, F(a))
                        self.assertNotEqual(value, F(b))
                    count += 1
        self.assertGreater(count, 0)
        print(f"independently checked binary64 root-coordinate brackets: {count}")

    def test_contract_adjuncts_and_scope(self):
        for dtype in corpus.FORMATS:
            for name in ("nan", "infinity", "y_nan", "nan_with_declaration", "finite_and_unresolved"):
                out = self.case(name, dtype)["expected"]
                self.assertEqual(out["classification"], "unresolved")
                self.assertEqual(out["status_before_sampling"], 3)
                self.assertTrue(out["unresolved_cells"])
                self.assertFalse(out["hole_cells"])
                if name != "finite_and_unresolved":
                    source.compare(out["exact"], {"kind": "absent", "points": [], "continua": []}, name)
            source.compare(self.case("finite_and_unresolved", dtype)["expected"]["exact"],
                           {"kind": "finite", "points": [(F(1, 2), F(1, 2))], "continua": []}, dtype)
            for name in ("nonfinite_empty", "one_column", "one_row", "x_hole"):
                self.assertEqual(self.case(name, dtype)["expected"]["classification"], "absent")
            for name in ("y_declaration", "nan_declaration"):
                self.assertEqual(self.case(name, dtype)["expected"]["classification"], "unique")
            self.assertTrue(self.case("x_hole", dtype)["expected"]["hole_cells"])
            edge = self.case("x_hole_edge", dtype)["expected"]
            self.assertTrue(edge["hole_cells"])
            self.assertTrue(source.exact.same_points(edge["exact"]["points"], [(1, F(1, 2))]))
            self.assertEqual(self.case("nodata_rounding", dtype)["expected"]["classification"],
                             "unique" if dtype == "f32" else "absent")
            self.assertEqual(self.case("hole", dtype)["scope"], "mathematical-only")
            self.assertEqual(self.case("x_hole", dtype)["scope"], "descriptor")
            self.assertEqual(self.case("at_W", dtype)["expected"]["status_before_sampling"], 1)
            self.assertEqual(self.case("remote_overlap", dtype)["expected"]["classification"], "ambiguous")
            overlap = self.case("boundary_overlap", dtype)["expected"]
            self.assertEqual(overlap["status_before_sampling"], 3)
            self.assertTrue(overlap["exact"]["outside_points"])
            self.assertTrue(any(p not in overlap["exact"]["outside_points"] for p in overlap["exact"]["points"]))

    def test_nonfinite_precedence_and_closed_domains(self):
        absent = {"kind": "absent", "points": [], "continua": []}
        for dtype in corpus.FORMATS:
            for name in ("hole_and_nonfinite", "one_column_nan", "one_row_nan"):
                with self.subTest(case=name, dtype=dtype):
                    case = self.case(name, dtype)
                    out = case["expected"]
                    self.assertEqual(case["scope"], "descriptor")
                    self.assertFalse(case["input"]["invalid"])
                    source.compare(out["exact"], absent, name)
                    self.assertEqual(out["classification"], "absent")
                    self.assertEqual(out["status_before_sampling"], 1)
                    self.assertFalse(out["unresolved_cells"])
                    self.assertFalse(out["domains"])
                    self.assertEqual(out["hole_cells"], ((0, 0),) if name == "hole_and_nonfinite" else ())
            for name, domains, unresolved in (
                ("nonfinite_line", [(0, 0, 0, 1)], ((0, 0),)),
                ("nonfinite_point", [(0, 0, 0, 0)], ((0, 0),)),
                ("nonfinite_band", [(F(5, 2), 1, 0, 1), (F(3, 2), 2, 0, 1)], ((1, 0),)),
            ):
                with self.subTest(case=name, dtype=dtype):
                    case = self.case(name, dtype)
                    out = case["expected"]
                    self.assertEqual(case["scope"], "descriptor")
                    source.compare(out["exact"], absent, name)
                    self.assertEqual([d["domain"] for d in out["domains"]], domains)
                    self.assertEqual(out["unresolved_cells"], unresolved)
                    self.assertFalse(out["hole_cells"])
                    self.assertEqual(out["classification"], "unresolved")
                    self.assertEqual(out["status_before_sampling"], 3)
            for name, finite in (
                ("ambiguity_and_unresolved", {"kind": "finite", "points": [(F(1, 2), F(1, 2)),
                    (F(3, 2), F(1, 2))], "continua": []}),
                ("continuum_and_unresolved", {"kind": "continuum", "points": [],
                    "continua": [source.rectangle((0, 1, F(1, 2), F(1, 2)))]}),
            ):
                with self.subTest(case=name, dtype=dtype):
                    case = self.case(name, dtype)
                    out = case["expected"]
                    self.assertEqual(case["scope"], "descriptor")
                    source.compare(out["exact"], finite, name)
                    self.assertTrue(out["unresolved_cells"])
                    self.assertEqual(out["classification"], "ambiguous")
                    self.assertEqual(out["status_before_sampling"], 3)

    def test_numerical_wrong_outcome_controls(self):
        controls = []
        def edit(name, label, action, error="classification|roots|continua|domains|hole_cells|unresolved_cells|brackets|outside_points", dtype="f64"):
            case = self.case(name, dtype)
            action(case)
            controls.append((label, case, error))
        def wrong_bit(c):
            raw = list(c["input"]["x"]["bits"])
            raw[1] = "4000000000000000"
            c["input"]["x"]["bits"] = raw
        def wrong_dtype(c):
            c["input"]["x"] = {"dtype": "f32", "bits": ["00000000", "00000001", "00000000", "00000001"]}
        edit("affine_identity", "wrong bit", wrong_bit)
        edit("affine_identity", "wrong dtype", wrong_dtype)
        edit("non_dyadic_affine", "copied unencoded root", lambda c: c["expected"]["exact"].update(points=[(F(5, 7), F(1, 2))]))
        edit("remote_overlap", "missing remote", lambda c: c["expected"]["exact"].update(points=c["expected"]["exact"]["points"][:1]))
        edit("two_roots", "false absence", lambda c: c["expected"]["exact"].update(kind="absent", points=[]))
        edit("constant", "collapsed continuum", lambda c: c["expected"]["exact"].update(kind="finite", continua=[]))
        edit("constant", "continuum domain", lambda c: c["expected"]["exact"]["continua"][0].update(domain=(0, 0, 0, 1)))
        edit("at_W", "removed band", lambda c: c["input"].update(band=False))
        edit("physical_clip", "physical extent", lambda c: c["input"].update(shape=[4, 2]))
        edit("point_domain", "restricted domain", lambda c: c["input"].update(domain=[corpus.bits(0)]*4))
        edit("x_hole", "filled X hole", lambda c: c["input"].update(x_nodata=None))
        for name in ("y_declaration", "nan_declaration"):
            edit(name, "invented hole "+name, lambda c: c["expected"].update(classification="absent", hole_cells=[(0, 0)]))
        for name in ("nan", "infinity", "y_nan", "nan_with_declaration", "finite_and_unresolved"):
            edit(name, "nonfinite absence "+name, lambda c: c["expected"].update(classification="absent", unresolved_cells=[]))
        edit("nonfinite_empty", "invented nonfinite uncertainty", lambda c: c["expected"].update(classification="unresolved", unresolved_cells=[(0, 0)]))
        edit("at_W", "half-open coverage", lambda c: c["expected"]["exact"].update(outside_points=[]))
        edit("non_dyadic_affine", "wide bracket", lambda c: c["expected"]["exact"].update(brackets=[[[corpus.bits(0), corpus.bits(1)]]*2]))
        for dtype in corpus.FORMATS:
            for name in ("hole_and_nonfinite", "one_column_nan", "one_row_nan"):
                edit(name, "invented uncertainty "+dtype, lambda c: c["expected"].update(
                    classification="unresolved", unresolved_cells=[(0, 0)]), dtype=dtype)
            for name in ("nonfinite_line", "nonfinite_point", "nonfinite_band"):
                edit(name, "nonfinite domain excluded "+dtype, lambda c: c["expected"].update(
                    classification="absent", unresolved_cells=[]), dtype=dtype)
            for name in ("nan", "infinity", "y_nan", "nan_with_declaration"):
                edit(name, "placeholder root "+dtype, lambda c: c["expected"]["exact"].update(
                    kind="finite", points=[(F(1, 2), F(1, 2))]), dtype=dtype)
            for name in ("ambiguity_and_unresolved", "continuum_and_unresolved"):
                edit(name, "ambiguity lost "+dtype, lambda c: c["expected"].update(classification="unresolved"), dtype=dtype)
            edit("ambiguity_and_unresolved", "dropped finite evidence "+dtype,
                 lambda c: c["expected"]["exact"].update(points=[(F(1, 2), F(1, 2))]), dtype=dtype)
            edit("continuum_and_unresolved", "dropped continuum evidence "+dtype,
                 lambda c: c["expected"]["exact"].update(continua=[]), dtype=dtype)
        for label, case, error in controls:
            with self.subTest(control=label), self.assertRaisesRegex(ValueError, error):
                corpus.verify([case], complete=False)
        print(f"encoded numerical wrong-outcome controls rejected: {len(controls)}")

    def test_missing_unknown_and_empty_populations(self):
        for pop in corpus.POPULATIONS:
            with self.subTest(population=pop), self.assertRaisesRegex(ValueError, "empty population"):
                corpus.verify([c for c in self.records if pop not in c["populations"]])
        for dtype in corpus.FORMATS:
            with self.subTest(dtype=dtype), self.assertRaises(ValueError):
                corpus.verify([c for c in self.records if c["input"]["x"]["dtype"] != dtype and c["input"]["y"]["dtype"] != dtype])
        for records in ([], self.records[:-1], self.records+[self.records[0]],
                        [dict(self.records[0], id="unknown")]):
            with self.subTest(membership=len(records)), self.assertRaises(ValueError):
                corpus.verify(records)

    def test_malformed_metadata_is_generator_error(self):
        for changes in ({"shape": [0, 1]}, {"node_shape": [2.0, 2]}, {"step": [corpus.bits(0)]*2},
                        {"offset": ["7ff0000000000000"]*2}, {"form": "unknown"}):
            inp = self.case("x_hole")["input"]
            inp.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                corpus.solve(inp)

    def test_focused_runner_requires_both_suites(self):
        for missing in ("oracle", "encoded"):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root/"tools").mkdir()
                (root/"python_tests").mkdir()
                shutil.copyfile(corpus.ROOT/"tools/test-native.sh", root/"tools/test-native.sh")
                other = "encoded" if missing == "oracle" else "oracle"
                (root/f"python_tests/test_geolocation_{other}.py").write_text(
                    "import unittest\nclass Test(unittest.TestCase):\n def test_present(self): pass\n")
                result = subprocess.run(["bash", str(root/"tools/test-native.sh"), "--geolocation-oracle"],
                    env={"PATH": str(Path(sys.executable).parent)+":/usr/bin:/bin", "PYTHON": sys.executable}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("empty test discovery", result.stderr)

    def test_check_rejects_missing_stale_pins_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            library = Path(temporary)/"raster"
            directory = library/"tests/data/geolocation_encoded"
            shutil.copytree(corpus.DEFAULT, directory)
            shutil.copytree(source.DEFAULT, library/"tests/data/geolocation")
            (library/"scripts").mkdir()
            for name in ("generate_geolocation_encoded.py", "generate_geolocation_oracle.py", "geolocation_exact.py",
                         "generate_geolocation_numeric.py", "geolocation_recovery.py", "fixture_manifest.py", "jpeg2000_evidence_identity.py", "geolocation_bounds.py", "geolocation_search.py", "geolocation_completion.py"):
                shutil.copyfile(corpus.ROOT/"scripts"/name, library/"scripts"/name)
            shutil.copyfile(corpus.ROOT/"LICENSE", library/"LICENSE")
            command = [sys.executable, "-m", "scripts.generate_geolocation_encoded", "--check"]
            baseline = subprocess.run(command, cwd=library, capture_output=True, text=True)
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            affine_text = (directory/"affine.rs").read_text()
            affine_row = affine_text.splitlines(keepends=True)[2]
            witness_text = (directory/"affine_witnesses.rs").read_text()
            witness_row = witness_text.splitlines(keepends=True)[2]
            linear_text = (directory/"linear.rs").read_text()
            linear_row = linear_text.splitlines(keepends=True)[2]
            loss_row = next(line for line in linear_text.splitlines(keepends=True) if 'id: "overlapping-brackets/raw/' in line)
            wide_row = next(line for line in linear_text.splitlines(keepends=True) if 'id: "geographic-decimal/physical/' in line)
            quadratic_text = (directory/"quadratic.rs").read_text()
            quadratic_row = quadratic_text.splitlines(keepends=True)[2]
            recovery_text = (directory/"recovery.rs").read_text()
            recovery_row = recovery_text.splitlines(keepends=True)[2]
            for name, replacement in (("cases.json", None), ("cases.json", "[]"),
                                      ("manifest.json", None), ("manifest.json", "{}"),
                                      ("cells.rs", None), ("cells.rs", ""),
                                      ("affine.rs", None), ("affine.rs", ""),
                                      ("affine.rs", affine_text.replace(affine_row, "", 1)),
                                      ("affine.rs", affine_text.replace(affine_row, affine_row*2, 1)),
                                      ("affine.rs", (directory/"affine.rs").read_text().replace("0x", "0x1", 1)),
                                      ("affine_witnesses.rs", None), ("affine_witnesses.rs", ""),
                                      ("affine_witnesses.rs", witness_text.replace(witness_row, "", 1)),
                                      ("affine_witnesses.rs", witness_text.replace(witness_row, witness_row*2, 1)),
                                      ("affine_witnesses.rs", witness_text.replace("0x", "0x1", 1)),
                                      ("linear.rs", None), ("linear.rs", ""),
                                      ("linear.rs", linear_text.replace(linear_row, "", 1)),
                                      ("linear.rs", linear_text.replace(linear_row, linear_row*2, 1)),
                                      ("linear.rs", linear_text.replace("0x", "0x1", 1)),
                                      ("linear.rs", linear_text.replace(loss_row, "", 1)),
                                      ("linear.rs", linear_text.replace(wide_row, "", 1)),
                                      ("quadratic.rs", None), ("quadratic.rs", ""),
                                      ("quadratic.rs", quadratic_text.replace(quadratic_row, "", 1)),
                                      ("quadratic.rs", quadratic_text.replace(quadratic_row, quadratic_row*2, 1)),
                                      ("quadratic.rs", quadratic_text.replace("0x", "0x1", 1)),
                                      ("recovery.rs", None), ("recovery.rs", ""),
                                      ("recovery.rs", recovery_text.replace(recovery_row, "", 1)),
                                      ("recovery.rs", recovery_text.replace(recovery_row, recovery_row*2, 1)),
                                      ("recovery.rs", recovery_text.replace("0x", "0x1", 1)),
                                      ("cells.rs", (directory/"cells.rs").read_text().replace("0x", "0x1", 1)),
                                      ("bounds.rs", None), ("bounds.rs", ""),
                                      ("bounds.rs", (directory/"bounds.rs").read_text().replace("0x", "0x1", 1)),
                                      ("completion.rs", None), ("completion.rs", ""),
                                      ("completion.rs", (directory/"completion.rs").read_text().replace("0x", "0x1", 1)),
                                      ("search.rs", None), ("search.rs", ""),
                                      ("search.rs", (directory/"search.rs").read_text().replace("0x", "0x1", 1))):
                path = directory/name
                saved = path.read_bytes()
                path.unlink() if replacement is None else path.write_text(replacement)
                result = subprocess.run(command, cwd=library, capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stderr)
                path.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
