# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier independent planning corpus integrity, equations and fail-closed controls."""

from copy import deepcopy
import hashlib
import json
import math
import unittest

from scripts import generate_geolocation_planning as oracle


class GeolocationPlanningOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads((oracle.DEFAULT/"cases.json").read_text())
        cls.manifest = json.loads((oracle.DEFAULT/"manifest.json").read_text())

    def test_independent_equations_and_complete_populations(self):
        populations = oracle.validate(self.cases)
        self.assertEqual(populations, self.manifest["populations"])
        self.assertEqual(len(self.cases), self.manifest["cases"])
        self.assertEqual(sum(len(c["expected"]["forward"]) for c in self.cases),
                         self.manifest["queries"])
        self.assertEqual(hashlib.sha256((oracle.DEFAULT/"cases.json").read_bytes()).hexdigest(),
                         self.manifest["sha256"]["cases.json"])
        self.assertEqual(hashlib.sha256(oracle.ROOT.joinpath(self.manifest["generator"]).read_bytes()).hexdigest(),
                         self.manifest["generator_sha256"])
        print("Independent geolocation planning populations:", populations)

    def test_expected_plane_grids_retain_registration_and_border_effects(self):
        records = {c["name"]: c for c in self.cases}
        dense = records["dense-13x7"]["expected"]["suggestion"]
        coarse = records["boundary-2x2-plane-13x7"]["expected"]["suggestion"]
        scale = math.sqrt(72500/218)
        for grid in (dense, coarse):
            self.assertTrue(grid["usable"])
            self.assertEqual((grid["width"], grid["height"]), (14, 4))
            self.assertAlmostEqual(oracle.value(grid["transform"][1]), scale, delta=1e-12)
        self.assertAlmostEqual(oracle.value(dense["transform"][5]), -scale*(1-1/4), delta=1e-12)
        self.assertAlmostEqual(oracle.value(coarse["transform"][5]), -scale, delta=1e-12)
        self.assertLess(70-4*scale, 0)
        self.assertGreater(4*scale/10, 7)

    def test_empty_omitted_changed_coordinates_and_registration_fail(self):
        for cases in ([], self.cases[:-1], self.cases+[self.cases[0]]):
            with self.assertRaises(ValueError):
                oracle.validate(cases)
        for field in ("forward", "inverse"):
            bad = deepcopy(self.cases)
            bad[0]["expected"][field] = []
            with self.assertRaises(ValueError):
                oracle.validate(bad)
        for field in ("forward", "inverse"):
            bad = deepcopy(self.cases)
            row = next(r for r in bad[0]["expected"][field] if r["ok"])
            row["xy"][0] = oracle.bits(oracle.value(row["xy"][0])+1)
            with self.assertRaises(ValueError):
                oracle.validate(bad)
        bad = deepcopy(self.cases)
        bad[0]["expected"]["forward"][0]["xy"].reverse()
        with self.assertRaises(ValueError):
            oracle.validate(bad)
        bad = deepcopy(self.cases)
        next(c for c in bad if c["center"])["center"] = False
        with self.assertRaises(ValueError):
            oracle.validate(bad)
        for key in ("source_query_bits", "ground_expected_bits"):
            bad = deepcopy(self.cases)
            bad[0][key][0][0] = oracle.bits(oracle.value(bad[0][key][0][0])+1)
            with self.assertRaises(ValueError):
                oracle.validate(bad)
        oracle.validate(self.cases)

    def test_reference_failure_and_invalid_outputs_are_not_usable_grids(self):
        failed = [c for c in self.cases if not c["expected"]["created"]]
        defects = [c for c in self.cases if c["expected"]["suggestion"] is not None
                   and not c["expected"]["suggestion"]["usable"]]
        self.assertTrue(failed)
        self.assertTrue(defects)
        for c in failed:
            self.assertIsNone(c["expected"]["suggestion"])
        for c in defects:
            s = c["expected"]["suggestion"]
            self.assertTrue(s["width"] <= 0 or s["height"] <= 0 or any(
                not math.isfinite(oracle.value(v)) for v in s["transform"]))
            bad = deepcopy(self.cases)
            next(r for r in bad if r["name"] == c["name"])["expected"]["suggestion"]["usable"] = True
            with self.assertRaises(ValueError):
                oracle.validate(bad)

    def test_separated_fold_inverse_selects_an_independent_exact_root(self):
        from fractions import Fraction as F

        case = next(c for c in self.cases if c["name"] == "fold-separated-laps")
        row = next(i for i, q in enumerate(case["source_queries"]) if q == [2.5, 1.5])
        x = [F(oracle.value(v)) for v in case["x"][0]]
        y = [F(oracle.value(v[0])) for v in case["y"]]
        world = [(x[2]+x[3])/2, (y[1]+y[2])/2]
        self.assertEqual([F(oracle.value(v)) for v in case["expected"]["forward"][row]["xy"]], world)
        roots = {F(i)+(world[0]-a)/(b-a) for i, (a, b) in enumerate(zip(x, x[1:]))
                 if a != b and min(a, b) <= world[0] <= max(a, b)}
        self.assertGreater(len(roots), 1)
        expected = case["expected"]["inverse"][row]
        self.assertTrue(expected["ok"])
        point = [oracle.value(v) for v in expected["xy"]]
        self.assertTrue(any(abs(point[0]-float(root)) < 1e-7 for root in roots))
        self.assertAlmostEqual(point[1], 1.5, delta=1e-7)


class GeolocationPlanningReferenceDefects(unittest.TestCase):
    def test_hole_success_flag_does_not_certify_a_finite_root(self):
        from fractions import Fraction as F

        cases = json.loads((oracle.DEFAULT/"cases.json").read_text())
        case = next(c for c in cases if c["name"] == "x-hole")
        root = [oracle.value(v) for v in case["expected"]["inverse"][0]["xy"]]
        world = [oracle.value(v) for v in case["expected"]["forward"][0]["xy"]]
        self.assertEqual(root, [-2, 1])
        self.assertEqual(world, [500000, 70])
        self.assertEqual(case["x"][1][1],case["x_nodata"])
        # At this line, the missing right neighbor selects the vertical edge.
        # Its parameter is zero, so the exact value is the retained edge node.
        self.assertEqual(F(root[1])/F(case["steps"][1]),1)
        edge = [F(oracle.value(case[axis][1][0])) for axis in ("x","y")]
        self.assertEqual(edge,[500000,60])
        self.assertNotEqual(edge,world)
        invalid=case["expected"]["inverse"][1]
        self.assertTrue(invalid["ok"])
        self.assertFalse(all(math.isfinite(oracle.value(v)) for v in invalid["xy"]))

    def test_fixed_queries_are_independent_of_reference_forward_rounding(self):
        cases=json.loads((oracle.DEFAULT/"cases.json").read_text())
        case=next(c for c in cases if c["name"]=="unequal-pair")
        self.assertNotEqual(case["ground_expected"][2][1],
                            oracle.value(case["expected"]["forward"][2]["xy"][1]))
        self.assertTrue(case["expected"]["inverse"][2]["ok"])
        self.assertFalse(case["expected"]["fixed_inverse"][2]["ok"])
        bad=deepcopy(cases)
        bad[0]["expected"]["fixed_inverse"]=[]
        with self.assertRaises(ValueError):
            oracle.validate(bad)


class GeolocationPlanningExactOrigin(unittest.TestCase):
    def test_centered_origin_has_nonbinary_parameter_and_exact_source_point(self):
        from fractions import Fraction as F

        case=next(c for c in json.loads((oracle.DEFAULT/"cases.json").read_text())
                  if c["name"]=="multi-block-center")
        nodes=[[[F(oracle.value(case[axis][j][i])) for axis in ("x","y")]
                for i in (3,4)] for j in (1,2)]
        target=[F(500000),F(70)]
        u=(target[0]-nodes[0][0][0])/(nodes[0][1][0]-nodes[0][0][0])
        v=(target[1]-nodes[0][0][1])/(nodes[1][0][1]-nodes[0][0][1])
        self.assertEqual([u,v],[F(1,2),F(9,10)])
        self.assertNotEqual(F(float(v)),v)
        self.assertTrue(case["center"])
        for axis,parameter in enumerate((u,v)):
            world=(1-v)*((1-u)*nodes[0][0][axis]+u*nodes[0][1][axis])+v*((1-u)*nodes[1][0][axis]+u*nodes[1][1][axis])
            self.assertEqual(world,target[axis])
            index=(3,1)[axis]
            source=F(case["offsets"][axis])+F(case["steps"][axis])*(index+F(1,2)+parameter)
            self.assertEqual(source,0)
