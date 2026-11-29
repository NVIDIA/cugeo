# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
import pathlib
import copy
import types
import unittest
from decimal import Decimal, localcontext
from unittest import mock

import numpy as np
import pytest


from tools.cugeo_proj_dev.oracle import laea_analytic, world_analytic
from tools.cugeo_proj_dev.oracle.analytic import (
    _DECIMAL_PI,
    _decimal_sin_small,
    compensated_hypot,
)
from tools.cugeo_proj_dev.qualification.identity import (
    NATIVE_PROFILES_GENERATOR,
    QualificationError,
    release_source_paths,
    source_bundle_identity,
)
from tools.cugeo_proj_dev.qualification.native_profiles import (
    azimuthal,
    cli,
    corpus as forward_corpora,
    evaluate,
    inverse_corpus as inverse_corpora,
    pairs,
)
from tools.cugeo_proj_dev.registry.operations import iter_2d_profiles


ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module", autouse=True)
def record_laea_arithmetic(record_testsuite_property):
    record_testsuite_property("laea_longdouble_nmant", np.finfo(np.longdouble).nmant)
    record_testsuite_property(
        "laea_longdouble_itemsize_bytes", np.dtype(np.longdouble).itemsize
    )


def _nonpolar_laea_decimal_inverse(pair, easting, northing, precision=80):
    """Invert rounded EPSG:9820 metre inputs for a registered nonpolar WGS84 setup.

    The spherical inverse determines the authalic unit vector in Decimal;
    latitude bisection solves the ellipsoidal integral using Decimal logarithms.
    EPSG Guidance Note 7-2, section 3.3.2 defines the authalic mapping:
    https://www.iogp.org/wp-content/uploads/2019/09/373-07-02.pdf
    Decimal.from_float preserves each binary64 metre input exactly; no forward
    seed or value from the analytic inverse supplies an expected coordinate.
    """
    with localcontext() as context:
        context.prec = precision

        def parameter(name):
            return Decimal.from_float(pairs._fixed_parameter(pair.profile, name, math.nan))

        flattening = 1 / Decimal("298.257223563")
        es = flattening * (2 - flattening)
        e = es.sqrt()

        def q(sine):
            return (1 - es) * (
                sine / (1 - es * sine * sine)
                + ((1 + e * sine) / (1 - e * sine)).ln() / (2 * e)
            )

        qp = q(Decimal(1))
        phi0 = parameter("latitude_of_natural_origin") * _DECIMAL_PI / 180
        sine_phi0 = _decimal_sin_small(phi0)
        sine_beta0 = q(sine_phi0) / qp
        cosine_beta0 = (1 - sine_beta0 * sine_beta0).sqrt()
        rq = (qp / 2).sqrt()
        d = _decimal_sin_small(_DECIMAL_PI / 2 - phi0) / (
            (1 - es * sine_phi0**2).sqrt() * rq * cosine_beta0
        )
        x = (Decimal.from_float(float(easting)) - parameter("false_easting")) / (6378137 * d)
        y = (Decimal.from_float(float(northing)) - parameter("false_northing")) * d / 6378137
        radius_squared = x * x + y * y
        cosine_c = 1 - radius_squared / (2 * rq * rq)
        sine_c_over_radius = (1 - radius_squared / (4 * rq * rq)).sqrt() / rq
        vector_x = x * sine_c_over_radius
        vector_y = cosine_beta0 * cosine_c - y * sine_beta0 * sine_c_over_radius
        vector_z = sine_beta0 * cosine_c + y * cosine_beta0 * sine_c_over_radius
        target_q = qp * vector_z
        longitude = (
            float(parameter("longitude_of_natural_origin"))
            + math.degrees(math.atan2(float(vector_x), float(vector_y)))
            + 180
        ) % 360 - 180
        lower, upper = -_DECIMAL_PI / 2, _DECIMAL_PI / 2
        for _ in range(4 * precision):
            midpoint = (lower + upper) / 2
            if q(_decimal_sin_small(midpoint)) < target_q:
                lower = midpoint
            else:
                upper = midpoint
        return longitude, float((lower + upper) / 2 * 180 / _DECIMAL_PI)


# The oracle findings of the custom WGS84 oblique LAEA corpus, keyed by the
# PROJ release that produced them. PROJ 9.5.1 misses the analytic polar
# anchors and spends more than half the one-micrometre budget at the margin
# point; PROJ 9.8.1 meets every polar anchor to within it. A PROJ release
# missing from this table is UNTESTED.
NONPOLAR_LAEA_ORACLE_FINDINGS = {
    "9.5.1": {
        "margin_findings": 1,
        "south_pole_proj_output": [0.07131375610569136, -11287623.585561758],
    },
    "9.8.1": {
        "margin_findings": 0,
        "south_pole_proj_output": None,
    },
    "9.9.0": {
        "margin_findings": 0,
        "south_pole_proj_output": None,
    },
}


class TestNativeProfileQualification(unittest.TestCase):
    def setUp(self):
        self.registry = json.loads((ROOT / "registry/operations.json").read_text())

    def test_cuda_device_uuid_is_canonical_and_exact(self):
        class Runtime:
            @staticmethod
            def deviceGetUuid(device):
                self.assertEqual(device, 3)
                return bytes.fromhex("2bf97bed11b751da2c1794e1946f5b06")

        class Cuda:
            runtime = Runtime()

        class CuPy:
            cuda = Cuda()

        self.assertEqual(
            cli._canonical_device_uuid(CuPy(), 3),
            "2bf97bed-11b7-51da-2c17-94e1946f5b06",
        )

    def test_laea_analytic_oracle_rejects_binary64_longdouble(self):
        original_finfo = np.finfo

        def portable_finfo(dtype):
            if dtype is np.longdouble:
                return types.SimpleNamespace(nmant=52)
            return original_finfo(dtype)

        with mock.patch.object(np, "finfo", side_effect=portable_finfo):
            with self.assertRaisesRegex(
                QualificationError, "more than binary64 mantissa precision"
            ):
                laea_analytic._laea_nonpolar_analytic_forward(None, -169.9, -35.1)

    def test_inventory_discovers_every_2d_registry_profile(self):
        expected = sum(
            profile.get("dimensions") == 2
            for operation in self.registry["operations"]
            for profile in operation.get("profiles", [])
        )
        discovered = list(iter_2d_profiles(self.registry))
        self.assertEqual(len(discovered), expected)
        self.assertEqual(
            {family for family, _ in discovered},
            set(self.registry["target_families"]),
        )

    def test_source_bundle_covers_release_inputs_in_stable_order(self):
        expected = {
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "src").rglob("*.rs")
            ),
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "kernels/cuda").rglob("*.cu")
            ),
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "kernels/cuda").rglob("*.cuh")
            ),
            *(
                path.relative_to(ROOT).as_posix()
                for path in (ROOT / "include").rglob("*.h")
            ),
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "config/cuda-build-contract.json",
            "registry/cuda_argument_layouts.json",
            "registry/operations.json",
            "schemas/qualification-record.schema.json",
            "tools/cugeo_proj_dev/evidence/device_identity.py",
            "tools/cugeo_proj_dev/oracle/__init__.py",
            "tools/cugeo_proj_dev/oracle/analytic.py",
            "tools/cugeo_proj_dev/oracle/laea_analytic.py",
            "tools/cugeo_proj_dev/oracle/native_profiles.py",
            "tools/cugeo_proj_dev/oracle/utm.py",
            "tools/cugeo_proj_dev/oracle/utm_retained.py",
            "tools/cugeo_proj_dev/oracle/world_analytic.py",
            "tools/cugeo_proj_dev/paths.py",
            "tools/cugeo_proj_dev/percentile.py",
            "tools/cugeo_proj_dev/qualification/identity.py",
            "tools/cugeo_proj_dev/qualification/native_profiles/__init__.py",
            "tools/cugeo_proj_dev/qualification/native_profiles/azimuthal.py",
            "tools/cugeo_proj_dev/qualification/native_profiles/cli.py",
            "tools/cugeo_proj_dev/qualification/native_profiles/corpus.py",
            "tools/cugeo_proj_dev/qualification/native_profiles/evaluate.py",
            "tools/cugeo_proj_dev/qualification/native_profiles/inverse_corpus.py",
            "tools/cugeo_proj_dev/qualification/native_profiles/pairs.py",
            "tools/cugeo_proj_dev/registry/operations.py",
            "tools/device_identity.py",
            "tools/qualify_native_profiles.py",
        }
        members = source_bundle_identity(
            release_source_paths(NATIVE_PROFILES_GENERATOR)
        )["members"]
        self.assertEqual([member["path"] for member in members], sorted(expected))

    def test_utm_profile_expands_all_zones_and_hemispheres(self):
        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "wgs84-utm"
        )
        forward = pairs.concrete_pairs(family, profile, "forward")
        inverse = pairs.concrete_pairs(family, profile, "inverse")
        self.assertEqual(len(forward), 120)
        self.assertEqual(len(inverse), 120)
        self.assertEqual(
            (forward[0].source, forward[0].target), ("EPSG:4326", "EPSG:32601")
        )
        self.assertEqual(
            (inverse[-1].source, inverse[-1].target), ("EPSG:32760", "EPSG:4326")
        )

    def test_explicit_pipeline_oracle_preserves_registered_sphere_radius(self):
        import pyproj

        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "custom-spherical-cea-lat-ts-30"
        )
        pair = pairs.concrete_pairs(family, profile, "inverse")[0]
        oracle, forward, inverse = pairs._oracle_transforms(pair, pyproj)
        exact_radius = "R=6371007.180918474"
        self.assertIn(exact_radius, forward.definition)
        self.assertIn(exact_radius, inverse.definition)
        self.assertIs(oracle, inverse)
        self.assertIsNotNone(forward.source_crs)
        self.assertIsNotNone(forward.target_crs)

        x = -1_615_568.966191102
        y = -7_356_604.846707375
        longitude, latitude = inverse.transform(x, y)
        radius = 6_371_007.180918474
        k0 = math.cos(math.radians(30.0))
        expected_longitude = math.degrees(x / (radius * k0))
        expected_latitude = math.degrees(math.asin(y * k0 / radius))
        self.assertEqual(longitude, expected_longitude)
        self.assertEqual(latitude, expected_latitude)

    def test_unknown_oracle_selection_fails_closed(self):
        import pyproj

        family, registered = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "custom-spherical-cea-lat-ts-30"
        )
        profile = copy.deepcopy(registered)
        profile["setup_validity"]["oracle_selection"]["kind"] = "future-oracle"
        pair = pairs.concrete_pairs(family, profile, "forward")[0]
        with self.assertRaisesRegex(
            QualificationError, "unsupported oracle selection"
        ):
            pairs._oracle_transforms(pair, pyproj)

    def test_moll_polar_analytic_uses_degree_space_pole_distance(self):
        import pyproj

        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "custom-moll-authalic-sphere"
        )
        pair = pairs.concrete_pairs(family, profile, "forward")[0]
        _, forward, _ = pairs._oracle_transforms(pair, pyproj)
        x, y = world_analytic._moll_analytic_polar_forward(
            pair, forward, 173.0, 89.99999999987547
        )
        self.assertEqual(x, 0.3069167933559421)
        self.assertEqual(y, 9_009_964.761231283)
        naive_half_distance = 0.5 * (math.pi / 2.0 - math.radians(89.99999999987547))
        naive_target = 2.0 * math.pi * math.sin(naive_half_distance) ** 2
        naive_u = math.cbrt(0.75 * naive_target)
        naive_x = (
            6_371_007.180918474
            * math.radians(173.0)
            * (2.0 * math.sqrt(2.0) / math.pi)
            * math.sin(naive_u)
        )
        self.assertGreater(abs(x - naive_x), 7.0e-6)

    def test_moll_polar_inverse_uses_rounded_projected_coordinate(self):
        import pyproj

        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "custom-moll-authalic-sphere"
        )
        pair = pairs.concrete_pairs(family, profile, "inverse")[0]
        _, forward, inverse = pairs._oracle_transforms(pair, pyproj)
        x, y = world_analytic._moll_analytic_polar_forward(
            pair, forward, 173.0, 89.99999999987547
        )
        longitude, latitude = world_analytic._moll_analytic_polar_inverse(pair, forward, x, y)
        self.assertEqual((x, y), (0.3069167933559421, 9_009_964.761231283))
        self.assertEqual(longitude, 157.66984154345593)
        self.assertEqual(latitude, 89.99999999985687)

        # The old inverse reconstructed the endpoint from rounded sqrt(2).
        # It reprojects closely, but is over eight micrometres from the unique
        # interior inverse and must therefore fail the coordinate-error gate.
        coordinate_error = evaluate._physical_errors(
            "inverse",
            inverse,
            np.asarray([135.12203400544524]),
            np.asarray([89.99999999981959]),
            np.asarray([longitude]),
            np.asarray([latitude]),
        )
        self.assertGreater(float(coordinate_error[0]), 8.0e-6)

        corpus = inverse_corpora.inverse_corpus(
            pair,
            forward,
            inverse,
            random_rows=1_000,
            seed=7,
            declared_inverse_bounds=pairs.inverse_bounds(profile),
        )
        analytic_rows = [
            index
            for index, category in enumerate(corpus.category)
            if category == "moll-inverse-analytic-polar-anchor"
        ]
        self.assertGreater(len(analytic_rows), 10)
        for analytic_row in analytic_rows:
            self.assertEqual(
                (corpus.expected_x[analytic_row], corpus.expected_y[analytic_row]),
                world_analytic._moll_analytic_polar_inverse(
                    pair,
                    forward,
                    corpus.x[analytic_row],
                    corpus.y[analytic_row],
                ),
            )
        row = corpus.category.index("moll-inverse-polar-degree-cancellation")
        self.assertEqual((corpus.x[row], corpus.y[row]), (x, y))
        self.assertEqual(
            (corpus.expected_x[row], corpus.expected_y[row]),
            (longitude, latitude),
        )

        focused = pairs.Corpus()
        focused.append(
            x,
            y,
            valid=True,
            status=0,
            category="moll-inverse-polar-degree-cancellation",
            expected=(longitude, latitude),
        )

        class FakeExecution:
            @staticmethod
            def wait():
                return (
                    np.asarray([135.12203400544524]),
                    np.asarray([89.99999999981959]),
                    np.asarray([0], dtype=np.uint8),
                )

            @staticmethod
            def close():
                return None

        class FakeTransformer:
            @staticmethod
            def enqueue_device(*_, **__):
                return FakeExecution()

        class FakeStream:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        class FakeCupy:
            float64 = np.float64
            bool_ = np.bool_

            @staticmethod
            def asarray(*args, **kwargs):
                return np.asarray(*args, **kwargs)

            @staticmethod
            def asnumpy(value):
                return np.asarray(value)

        result = evaluate.evaluate_corpus(
            pair,
            focused,
            FakeTransformer(),
            inverse,
            forward,
            FakeCupy(),
            FakeStream(),
            1.0e-6,
        )
        self.assertEqual(result["result"], "fail")
        self.assertEqual(
            result["comparison_metric"],
            "maximum of target-geographic error and independent "
            "forward-projection residual in metres",
        )
        self.assertGreater(result["errors"][0]["inverse_coordinate_error_metres"], 8e-6)
        self.assertLess(result["errors"][0]["inverse_forward_residual_metres"], 1e-6)

    def test_compensated_radial_predicate_resolves_rotated_boundaries(self):
        cases = (
            (
                "custom-ortho-equatorial-authalic-sphere",
                (556_989.7807212716, 6_346_611.268119634),
                (556_989.7807212716, 6_346_611.268119635),
            ),
            (
                "custom-gnom-equatorial-authalic-sphere",
                (19_003_796.094409265, -60_587_096.52311585),
                (19_003_796.094409265, -60_587_096.52311586),
            ),
            (
                "custom-aeqd-south-polar-authalic-sphere",
                (-14_382_696.136732548, -13_175_727.827020695),
                (-14_382_696.13673255, -13_175_727.827020695),
            ),
        )
        for profile_id, inside, outside in cases:
            with self.subTest(profile=profile_id):
                _, profile = next(
                    (family, profile)
                    for family, profile in iter_2d_profiles(self.registry)
                    if profile["id"] == profile_id
                )
                radius = pairs._fixed_parameter(profile, "sphere_radius", math.nan)
                maximum = pairs._required_domain_number(
                    profile, "inverse", "maximum_normalized_rho"
                )
                limit = radius * maximum
                self.assertLessEqual(compensated_hypot(*inside), limit)
                self.assertGreater(compensated_hypot(*outside), limit)

    def test_numeric_domains_drive_boundary_and_adjacent_rows(self):
        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "epsg-3857-web-mercator"
        )
        pair = pairs.concrete_pairs(family, profile, "forward")[0]
        corpus, bounds = forward_corpora.forward_corpus(pair, random_rows=8, seed=7)
        self.assertEqual(bounds[0], (-540.0, 540.0))
        self.assertEqual(
            set(corpus.expected_status),
            {0, 1, 2, 3},
        )
        self.assertIn("adjacent-outside", corpus.category)
        self.assertIn("null-precedence", corpus.category)
        self.assertIn("random-interior", corpus.category)

    def test_explained_inverse_bounds_accept_native_projected_units(self):
        identity = {
            "implementation_limits": {"parameters": {
                "inverse_x_native_units": [-328_083_989.5013123, 328_083_989.5013123],
                "inverse_y_native_units": [-328_083_989.5013123, 328_083_989.5013123],
                "x_unit_to_metre": 0.3048,
                "y_unit_to_metre": 0.3048,
            }}
        }
        self.assertEqual(
            pairs.explained_inverse_bounds(identity),
            (
                (-328_083_989.5013123, 328_083_989.5013123),
                (-328_083_989.5013123, 328_083_989.5013123),
            ),
        )

    def test_nonpolar_laea_polar_inverse_anchors_match_decimal_model(self):
        import pyproj

        checked_profiles = []
        for family, profile in iter_2d_profiles(self.registry):
            pair = pairs.concrete_pairs(family, profile, "inverse")[0]
            if laea_analytic._laea_nonpolar_setup(pair) is None:
                continue
            checked_profiles.append(pair.profile_id)
            _, oracle_forward, oracle_inverse = pairs._oracle_transforms(pair, pyproj)
            corpus = inverse_corpora.inverse_corpus(
                pair,
                oracle_forward,
                oracle_inverse,
                random_rows=1,
                seed=7,
                declared_inverse_bounds=pairs.inverse_bounds(profile),
            )
            anchors = [
                row for row, category in enumerate(corpus.category)
                if category == "laea-inverse-analytic-polar-anchor"
            ]
            self.assertTrue(anchors, pair.profile_id)
            geod = oracle_inverse.target_crs.get_geod()
            for row in anchors:
                x, y = corpus.x[row], corpus.y[row]
                with self.subTest(profile=pair.profile_id, row=row, x=x.hex(), y=y.hex()):
                    self.assertTrue(corpus.valid[row])
                    self.assertEqual(corpus.expected_status[row], 0)
                    expected = _nonpolar_laea_decimal_inverse(pair, x, y)
                    self.assertEqual(
                        expected,
                        _nonpolar_laea_decimal_inverse(pair, x, y, precision=60),
                    )
                    _, _, error = geod.inv(
                        *expected, corpus.expected_x[row], corpus.expected_y[row]
                    )
                    self.assertLessEqual(abs(error), pairs.ONE_MICROMETRE)
        self.assertTrue(checked_profiles)

    def test_nonpolar_laea_corpora_pin_antipode_and_strict_outline(self):
        import pyproj

        family, registered = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "custom-laea-equatorial"
        )
        profile = copy.deepcopy(registered)
        profile["id"] = "custom-wgs84-oblique-laea"
        profile["target"] = (
            "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 "
            "+datum=WGS84 +units=m +type=crs"
        )
        for parameter in profile["parameters"]:
            if parameter["id"] == "latitude_of_natural_origin":
                parameter["value"] = 35.0
            elif parameter["id"] == "longitude_of_natural_origin":
                parameter["value"] = 10.0
        pair = pairs.concrete_pairs(family, profile, "forward")[0]
        forward_corpus, _ = forward_corpora.forward_corpus(pair, random_rows=1, seed=7)
        exact = forward_corpus.category.index("laea-antipode-exact")
        guard = forward_corpus.category.index("laea-antipode-numerical-guard")
        self.assertEqual(
            (forward_corpus.x[exact], forward_corpus.y[exact]), (-170.0, -35.0)
        )
        self.assertEqual(forward_corpus.expected_status[exact], 3)
        self.assertEqual(forward_corpus.expected_status[guard], 3)

        _, oracle_forward, oracle_inverse = pairs._oracle_transforms(pair, pyproj)
        forward_corpora.fill_forward_oracle(forward_corpus, oracle_forward, pair)
        antipode_anchors = [
            index
            for index, category in enumerate(forward_corpus.category)
            if category == "laea-analytic-near-antipode"
        ]
        self.assertEqual(len(antipode_anchors), 5)
        worst = antipode_anchors[0]
        self.assertLessEqual(
            math.hypot(
                forward_corpus.expected_x[worst] - (-3_598_667.9357640896),
                forward_corpus.expected_y[worst] - (-12_214_859.670100506),
            ),
            1.0e-6,
        )
        large_corpus_extreme = antipode_anchors[2]
        self.assertLessEqual(
            math.hypot(
                forward_corpus.expected_x[large_corpus_extreme] - 12_735_931.391276425,
                forward_corpus.expected_y[large_corpus_extreme] - 630_937.2272882887,
            ),
            3.0e-8,
        )
        cold_path_crossover = antipode_anchors[3]
        self.assertLessEqual(
            math.hypot(
                forward_corpus.expected_x[cold_path_crossover] - (-4_659_127.325506322),
                forward_corpus.expected_y[cold_path_crossover]
                - (-11_845_312.011676554),
            ),
            3.0e-8,
        )
        oracle_crossover_margin = antipode_anchors[4]
        self.assertLessEqual(
            math.hypot(
                forward_corpus.expected_x[oracle_crossover_margin]
                - float.fromhex("0x1.3b206cfb284e0p+23"),
                forward_corpus.expected_y[oracle_crossover_margin]
                - float.fromhex("0x1.c74b67d18f6bbp+22"),
            ),
            3.0e-8,
        )
        polar_margin_point = laea_analytic._laea_nonpolar_polar_oracle_margin_point(pair)
        self.assertIsNotNone(polar_margin_point)
        polar_margin_row = next(
            index
            for index, coordinates in enumerate(
                zip(forward_corpus.x, forward_corpus.y, strict=True)
            )
            if coordinates == polar_margin_point
        )
        self.assertEqual(
            forward_corpus.category[polar_margin_row], "laea-analytic-polar-cap"
        )
        self.assertLessEqual(
            math.hypot(
                forward_corpus.expected_x[polar_margin_row]
                - float.fromhex("-0x1.aa1d5e5185311p+17"),
                forward_corpus.expected_y[polar_margin_row]
                - float.fromhex("-0x1.5850debc9d8edp+23"),
            ),
            3.0e-8,
        )
        inverse_pair = pairs.concrete_pairs(family, profile, "inverse")[0]
        inverse_corpus = inverse_corpora.inverse_corpus(
            inverse_pair,
            oracle_forward,
            oracle_inverse,
            random_rows=1,
            seed=7,
            declared_inverse_bounds=pairs.inverse_bounds(profile),
        )
        analytic_polar_rows = [
            index
            for index, category in enumerate(inverse_corpus.category)
            if category == "laea-inverse-analytic-polar-anchor"
        ]
        self.assertGreaterEqual(len(analytic_polar_rows), 70)
        analytic_antipode_rows = [
            index
            for index, category in enumerate(inverse_corpus.category)
            if category == "laea-inverse-analytic-near-antipode"
        ]
        self.assertCountEqual(
            [(inverse_corpus.x[row], inverse_corpus.y[row])
             for row in analytic_antipode_rows],
            [(forward_corpus.expected_x[row], forward_corpus.expected_y[row])
             for row in antipode_anchors],
        )
        geod = oracle_inverse.target_crs.get_geod()
        for row in analytic_antipode_rows:
            x, y = inverse_corpus.x[row], inverse_corpus.y[row]
            with self.subTest(antipode_row=row, x=x.hex(), y=y.hex()):
                self.assertTrue(inverse_corpus.valid[row])
                self.assertEqual(inverse_corpus.expected_status[row], 0)
                independent = _nonpolar_laea_decimal_inverse(inverse_pair, x, y)
                self.assertEqual(
                    independent,
                    _nonpolar_laea_decimal_inverse(inverse_pair, x, y, precision=60),
                )
                distance = geod.inv(
                    *independent,
                    inverse_corpus.expected_x[row], inverse_corpus.expected_y[row],
                )[2]
                self.assertLessEqual(abs(distance), pairs.ONE_MICROMETRE)
                expected_longitude, expected_latitude = (
                    laea_analytic._laea_nonpolar_analytic_inverse(inverse_pair, x, y)
                )
                self.assertAlmostEqual(
                    inverse_corpus.expected_x[row], expected_longitude, places=14
                )
                self.assertAlmostEqual(
                    inverse_corpus.expected_y[row], expected_latitude, places=14
                )
        forward_findings = [
            finding
            for finding in inverse_corpus.oracle_findings
            if finding["kind"] == "proj-violates-analytic-anchor"
        ]
        self.assertTrue(forward_findings)
        self.assertTrue(
            all(
                finding["difference_metres"] > pairs.ONE_MICROMETRE
                for finding in forward_findings
            )
        )
        geod = oracle_inverse.target_crs.get_geod()
        for latitude in (89.999999, -89.999999):
            x, y = laea_analytic._laea_nonpolar_analytic_polar_forward(
                inverse_pair, 10.0, latitude
            )
            row = next(
                index
                for index, (candidate_x, candidate_y) in enumerate(
                    zip(inverse_corpus.x, inverse_corpus.y, strict=True)
                )
                if candidate_x == x and candidate_y == y
                and inverse_corpus.category[index]
                == "laea-inverse-analytic-polar-anchor"
            )
            self.assertEqual(
                inverse_corpus.category[row], "laea-inverse-analytic-polar-anchor"
            )
            self.assertEqual(inverse_corpus.expected_status[row], 0)
            self.assertTrue(inverse_corpus.valid[row])
            self.assertEqual(inverse_corpus.expected_x[row], 10.0)
            self.assertEqual(x, 0.0)
            expected = _nonpolar_laea_decimal_inverse(
                inverse_pair, inverse_corpus.x[row], inverse_corpus.y[row]
            )
            _, _, error = geod.inv(
                *expected,
                inverse_corpus.expected_x[row],
                inverse_corpus.expected_y[row],
            )
            self.assertLessEqual(abs(error), pairs.ONE_MICROMETRE)
            for displacement in (-2e-5, 0.0, 2e-5):
                with self.subTest(latitude=latitude, displacement=displacement):
                    northing = float(y + displacement)
                    expected = _nonpolar_laea_decimal_inverse(inverse_pair, x, northing)
                    self.assertEqual(
                        expected,
                        _nonpolar_laea_decimal_inverse(
                            inverse_pair, x, northing, precision=60
                        ),
                    )
                    longitude_out, latitude_out = (
                        laea_analytic._laea_nonpolar_analytic_inverse(
                            inverse_pair, x, northing
                        )
                    )
                    _, _, error = geod.inv(
                        *expected, longitude_out, latitude_out
                    )
                    self.assertLessEqual(abs(error), pairs.ONE_MICROMETRE)
        for latitude in (88.0, -88.0):
            x, y = laea_analytic._laea_nonpolar_analytic_polar_forward(
                inverse_pair, 10.0, latitude
            )
            anchor_rows = [
                index
                for index, (candidate_x, candidate_y) in enumerate(
                    zip(inverse_corpus.x, inverse_corpus.y, strict=True)
                )
                if candidate_x == x
                and candidate_y == y
                and inverse_corpus.category[index]
                == "laea-inverse-analytic-polar-anchor"
            ]
            self.assertTrue(anchor_rows)
            self.assertEqual(x, 0.0)
            independent = _nonpolar_laea_decimal_inverse(inverse_pair, x, y)
            self.assertEqual(independent[0], 10.0)
            expected = laea_analytic._laea_nonpolar_analytic_inverse(inverse_pair, x, y)
            for row in anchor_rows:
                self.assertEqual(inverse_corpus.expected_status[row], 0)
                self.assertTrue(inverse_corpus.valid[row])
                self.assertEqual(inverse_corpus.expected_x[row], 10.0)
                distance = geod.inv(
                    *independent,
                    inverse_corpus.expected_x[row], inverse_corpus.expected_y[row],
                )[2]
                self.assertLessEqual(abs(distance), pairs.ONE_MICROMETRE)
                self.assertEqual(
                    (inverse_corpus.expected_x[row], inverse_corpus.expected_y[row]),
                    expected,
                )
        outside_cap = float(
            np.nextafter(
                90.0 - laea_analytic.LAEA_ANALYTIC_POLAR_CAP_DEGREES,
                0.0,
            )
        )
        outside_x, outside_y = pairs._oracle_transform(
            oracle_forward, [10.0], [outside_cap]
        )
        outside_row = next(
            index
            for index, (candidate_x, candidate_y) in enumerate(
                zip(inverse_corpus.x, inverse_corpus.y, strict=True)
            )
            if candidate_x == outside_x[0] and candidate_y == outside_y[0]
        )
        self.assertEqual(
            inverse_corpus.category[outside_row],
            "independent-projected-input",
        )
        for latitude in (-90.0, 90.0):
            anchors = {
                laea_analytic._laea_nonpolar_analytic_polar_forward(
                    inverse_pair, longitude, latitude
                )
                for longitude in (-180.0, 10.0, 180.0)
            }
            self.assertEqual(len(anchors), 1)
        high_precision_anchors = (
            (151.0, 90.0, 0.0, 5_891_056.989222507),
            (151.0, -90.0, 0.0, -11_287_623.499111794),
            (151.0, 89.999999, 0.079348212072734, 5_891_057.066117274),
            (151.0, -89.999999, 0.1520360019177645, -11_287_623.539243486),
        )
        for longitude, latitude, expected_x, expected_y in high_precision_anchors:
            x, y = laea_analytic._laea_nonpolar_analytic_polar_forward(
                inverse_pair, longitude, latitude
            )
            self.assertLessEqual(math.hypot(x - expected_x, y - expected_y), 1e-8)
        geod = pyproj.Geod(ellps="WGS84")
        cap_latitude = 90.0 - laea_analytic.LAEA_ANALYTIC_POLAR_CAP_DEGREES
        equatorial_pair = pairs.concrete_pairs(family, registered, "inverse")[0]
        for candidate, origin in ((inverse_pair, (10, 35)), (equatorial_pair, (0, 0))):
            for longitude in (10.0, 151.0, -80.0, 180.0):
                for magnitude in (
                    90.0,
                    89.999999,
                    89.999,
                    89.0,
                    cap_latitude,
                    float(np.nextafter(cap_latitude, 90.0)),
                    float(np.nextafter(cap_latitude, 0.0)),
                ):
                    for sign in (-1.0, 1.0):
                        latitude = sign * magnitude
                        with self.subTest(
                            origin=origin, longitude=longitude, latitude=latitude
                        ):
                            x, y = laea_analytic._laea_nonpolar_analytic_forward(
                                candidate, longitude, latitude
                            )
                            expected = _nonpolar_laea_decimal_inverse(candidate, x, y)
                            actual = laea_analytic._laea_nonpolar_analytic_inverse(
                                candidate, x, y
                            )
                            distance = geod.inv(*expected, *actual)[2]
                            self.assertLessEqual(abs(distance), pairs.ONE_MICROMETRE)
        boundary = inverse_corpus.category.index("laea-inverse-outline-first-rejected")
        outside = inverse_corpus.category.index("laea-inverse-outline-adjacent-outside")
        self.assertEqual(inverse_corpus.expected_status[boundary], 3)
        self.assertEqual(inverse_corpus.expected_status[outside], 3)
        a, rq, d, latitude0 = laea_analytic._laea_nonpolar_setup(inverse_pair)
        self.assertEqual(latitude0, 35.0)
        adjusted = (inverse_corpus.x[boundary] / a) / d
        self.assertGreaterEqual(laea_analytic._laea_precise_hypot(adjusted, 0.0), 2.0 * rq)

        expected_findings = NONPOLAR_LAEA_ORACLE_FINDINGS.get(pyproj.proj_version_str)
        if expected_findings is None:
            self.skipTest(
                "UNTESTED: no recorded non-polar LAEA oracle findings for PROJ "
                f"{pyproj.proj_version_str}; recorded for "
                f"{', '.join(sorted(NONPOLAR_LAEA_ORACLE_FINDINGS))}"
            )
        forward_margin_findings = [
            finding
            for finding in forward_corpus.oracle_findings
            if finding["kind"] == "proj-near-precision-budget"
        ]
        inverse_margin_findings = [
            finding
            for finding in inverse_corpus.oracle_findings
            if finding["kind"] == "proj-near-precision-budget"
        ]
        self.assertEqual(
            len(forward_margin_findings), expected_findings["margin_findings"]
        )
        self.assertEqual(
            len(inverse_margin_findings), expected_findings["margin_findings"]
        )
        for finding in forward_margin_findings:
            self.assertEqual(finding["row"], polar_margin_row)
        inverse_margin_point = laea_analytic._laea_nonpolar_analytic_polar_forward(
            inverse_pair, *polar_margin_point
        )
        inverse_margin_rows = [
            index
            for index, coordinates in enumerate(
                zip(inverse_corpus.x, inverse_corpus.y, strict=True)
            )
            if coordinates == inverse_margin_point
            and inverse_corpus.category[index] == "laea-inverse-analytic-polar-anchor"
        ]
        self.assertEqual(len(inverse_margin_rows), 1)
        for finding in inverse_margin_findings:
            self.assertEqual(finding["row"], inverse_margin_rows[0])
        for finding in (*forward_margin_findings, *inverse_margin_findings):
            self.assertGreater(finding["difference_metres"], 0.9e-6)
            self.assertLessEqual(finding["difference_metres"], pairs.ONE_MICROMETRE)
        polar_anchor_outputs = [
            finding["proj_output"]
            for finding in forward_findings
            if finding["category"] == "laea-inverse-analytic-polar-anchor"
        ]
        if expected_findings["south_pole_proj_output"] is None:
            self.assertEqual(polar_anchor_outputs, [])
        else:
            self.assertIn(
                expected_findings["south_pole_proj_output"], polar_anchor_outputs
            )

    def test_utm_adjacent_rows_are_outside_after_fp64_wrap_normalization(self):
        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "wgs84-utm"
        )
        for pair in pairs.concrete_pairs(family, profile, "forward"):
            corpus, _ = forward_corpora.forward_corpus(pair, random_rows=1, seed=7)
            zone, _ = pairs._utm_zone_and_hemisphere(pair.target)
            centre = -183.0 + 6.0 * zone
            rows = [
                index
                for index, category in enumerate(corpus.category)
                if category == "adjacent-outside"
                and corpus.expected_status[index] == 3
                and abs(pairs._utm_delta(corpus.x[index], centre)) > 3.0
            ]
            self.assertEqual(len(rows), 2, pair.target)

    def test_union_longitude_domain_is_loaded_without_filling_the_gap(self):
        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "epsg-9191-niwa-albers"
        )
        pair = pairs.concrete_pairs(family, profile, "forward")[0]
        longitudes, latitudes = pairs.geographic_intervals(pair)
        self.assertEqual(longitudes, [(-180.0, -169.99), (155.0, 180.0)])
        self.assertEqual(latitudes, (-60.0, -25.0))
        corpus, _ = forward_corpora.forward_corpus(pair, random_rows=32, seed=7)
        random_longitudes = [
            corpus.x[index]
            for index, category in enumerate(corpus.category)
            if category == "random-interior"
        ]
        self.assertTrue(
            all(pairs._inside_any(value, longitudes) for value in random_longitudes)
        )

    def test_eck4_forward_corpus_densely_covers_bounded_solver_transition(self):
        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "custom-eck4-authalic-sphere"
        )
        pair = pairs.concrete_pairs(family, profile, "forward")[0]
        corpus, _ = forward_corpora.forward_corpus(pair, random_rows=1, seed=7)
        polar_rows = [
            index
            for index, category in enumerate(corpus.category)
            if category == "eck4-bounded-solver-polar-transition"
        ]
        self.assertGreater(len(polar_rows), 9_000)
        magnitudes = [abs(corpus.y[index]) for index in polar_rows]
        longitudes = [corpus.x[index] for index in polar_rows]
        self.assertTrue(any(math.isclose(value, 89.996) for value in magnitudes))
        self.assertIn(90.0, magnitudes)
        self.assertIn(-180.0, longitudes)
        self.assertIn(180.0, longitudes)
        self.assertTrue(all(corpus.expected_status[index] == 0 for index in polar_rows))

    def test_eck4_inverse_corpus_covers_convergence_bands_and_fixed_regression(self):
        import pyproj

        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "custom-eck4-authalic-sphere"
        )
        pair = pairs.concrete_pairs(family, profile, "inverse")[0]
        _, forward, inverse = pairs._oracle_transforms(pair, pyproj)
        corpus = inverse_corpora.inverse_corpus(
            pair,
            forward,
            inverse,
            random_rows=1,
            seed=7,
            declared_inverse_bounds=pairs.inverse_bounds(profile),
        )

        transition_rows = [
            index
            for index, category in enumerate(corpus.category)
            if category == "eck4-inverse-bounded-solver-convergence-transition"
        ]
        seed_longitude: list[float] = []
        seed_latitude: list[float] = []
        for magnitude in inverse_corpora.ECKERT4_INVERSE_CONVERGENCE_LATITUDES:
            for adjacent in (
                float(np.nextafter(magnitude, 0.0)),
                magnitude,
                float(np.nextafter(magnitude, math.inf)),
            ):
                for sign in (-1.0, 1.0):
                    for longitude in (-179.999, 179.999):
                        seed_longitude.append(longitude)
                        seed_latitude.append(math.copysign(adjacent, sign))
        expected_x, expected_y = pairs._oracle_transform(
            forward, seed_longitude, seed_latitude
        )
        self.assertEqual(len(transition_rows), 108)
        self.assertEqual(
            [corpus.x[index] for index in transition_rows], expected_x.tolist()
        )
        self.assertEqual(
            [corpus.y[index] for index in transition_rows], expected_y.tolist()
        )
        self.assertTrue(
            all(corpus.expected_status[index] == 0 for index in transition_rows)
        )

        fixture_rows = [
            index
            for index, category in enumerate(corpus.category)
            if category == "eck4-inverse-large-batch-regression"
        ]
        self.assertEqual(len(fixture_rows), 1)
        fixture = fixture_rows[0]
        self.assertEqual(corpus.x[fixture], 8_338_215.515088013)
        self.assertEqual(corpus.y[fixture], -8_444_199.716647502)
        self.assertEqual(corpus.expected_status[fixture], 0)

    def test_epsg_6932_forward_corpus_keeps_near_pole_rounding_regression(self):
        family, profile = next(
            (family, profile)
            for family, profile in iter_2d_profiles(self.registry)
            if profile["id"] == "epsg-6932-south-polar-laea"
        )
        pair = pairs.concrete_pairs(family, profile, "forward")[0]
        corpus, _ = forward_corpora.forward_corpus(pair, random_rows=1, seed=7)
        rows = [
            index
            for index, category in enumerate(corpus.category)
            if category == "laea-south-near-pole-log-rounding"
        ]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(corpus.x[row], 29.11605739283317)
        self.assertEqual(corpus.y[row], -89.98385011137933)
        self.assertEqual(corpus.expected_status[row], 0)
        analytic = laea_analytic._laea_south_polar_analytic_forward(
            pair, corpus.x[row], corpus.y[row]
        )
        self.assertAlmostEqual(analytic[0], 877.7154898555488, delta=1e-9)
        self.assertAlmostEqual(analytic[1], 1575.9040161971755, delta=1e-9)
        dense_rows = [
            index
            for index, category in enumerate(corpus.category)
            if category == "laea-south-dense-near-pole"
        ]
        self.assertGreater(len(dense_rows), 20_000)
        self.assertEqual(min(corpus.y[index] for index in dense_rows), -90.0)
        self.assertEqual(max(corpus.y[index] for index in dense_rows), -89.9)
        self.assertTrue(all(corpus.expected_status[index] == 0 for index in dense_rows))

    def test_extended_wave1_profiles_expose_numeric_qualification_rectangles(self):
        expected = {
            "epsg-3994-mercator-variant-b": (
                ((-180.0, 180.0), (-89.0, 89.0)),
                (
                    (-15144333.320532927, 15144333.320532927),
                    (-22823765.014294703, 22823765.014294703),
                ),
            ),
            "custom-eqc-lat-ts-30": (
                ((-180.0, 180.0), (-90.0, 90.0)),
                (
                    (-17167530.44516137, 17567530.44516137),
                    (-10101965.729312722, 9901965.729312722),
                ),
            ),
        }
        for profile_id, (geographic, projected) in expected.items():
            family, profile = next(
                (family, profile)
                for family, profile in iter_2d_profiles(self.registry)
                if profile["id"] == profile_id
            )
            pair = pairs.concrete_pairs(family, profile, "forward")[0]
            longitude, latitude = pairs.geographic_intervals(pair)
            self.assertEqual((longitude[0], latitude), geographic)
            self.assertEqual(pairs.inverse_bounds(profile), projected)

    def test_inverse_metric_has_a_finite_pole_fallback(self):
        class FakeGeod:
            a = 6_378_137.0

            @staticmethod
            def inv(*_):
                return None, None, np.asarray([math.nan, math.nan])

        class FakeCrs:
            @staticmethod
            def get_geod():
                return FakeGeod()

        class FakeOracle:
            target_crs = FakeCrs()

        error = evaluate._physical_errors(
            "inverse",
            FakeOracle(),
            np.asarray([47.0, 1.0]),
            np.asarray([90.0, 1.0]),
            np.asarray([-125.0, 1.0]),
            np.asarray([90.0, 1.0]),
        )
        self.assertTrue(np.isfinite(error[0]))
        self.assertLess(error[0], 1e-6)
        self.assertTrue(math.isnan(error[1]))

    def test_ulp_distance_handles_signed_zero_and_adjacent_values(self):
        self.assertEqual(evaluate.ulp_distance(-0.0, 0.0), 0)
        self.assertEqual(
            evaluate.ulp_distance(
                float.fromhex("0x1.0000000000001p+0"),
                1.0,
            ),
            1,
        )

    def test_oracle_round_trip_snaps_one_ulp_past_declared_poles(self):
        bounds = (-90.0, 90.0)
        below = float.fromhex("-0x1.6800000000001p+6")
        above = float.fromhex("0x1.6800000000001p+6")
        self.assertEqual(pairs._snap_oracle_boundary(below, bounds), -90.0)
        self.assertEqual(pairs._snap_oracle_boundary(above, bounds), 90.0)
        self.assertEqual(
            pairs._snap_oracle_boundary(90.0 + 1e-9, bounds),
            90.0 + 1e-9,
        )

    def test_azimuthal_machine_domains_classify_conditioned_rows(self):
        expected = {
            "ortho": (-1e-10, 0.99999975, 3.0461711048092607e-6),
            "gnom": (
                0.09983341664682815,
                9.966644423259238,
                6.853876286603653e-6,
            ),
            "aeqd": (
                -0.9968017063026194,
                3.061592653589793,
                9.869571931435075e-6,
            ),
        }
        for family, values in expected.items():
            profile = next(
                profile
                for candidate_family, profile in iter_2d_profiles(self.registry)
                if candidate_family == family and "equatorial" in profile["id"]
            )
            self.assertEqual(profile["implementation_limits"]["forward"]["minimum_cos_c"], values[0])
            self.assertEqual(
                profile["implementation_limits"]["inverse"]["maximum_normalized_rho"],
                values[1],
            )
            self.assertEqual(
                profile["implementation_limits"]["inverse"]["minimum_cos_latitude_squared"],
                values[2],
            )
            self.assertEqual(
                profile["implementation_limits"]["inverse"]["centre_max_normalized_rho"],
                1e-14,
            )
            pair = pairs.concrete_pairs(family, profile, "forward")[0]
            self.assertTrue(azimuthal._azimuthal_forward_within_implementation_limits(pair, 0.0, 0.0))
            self.assertFalse(azimuthal._azimuthal_forward_within_implementation_limits(pair, 180.0, 0.0))

            inverse_pair = pairs.concrete_pairs(family, profile, "inverse")[0]
            self.assertTrue(
                azimuthal._azimuthal_inverse_within_implementation_limits(
                    inverse_pair, 0.0, 0.0, 0.0, 0.0
                )
            )
            radius = pairs._fixed_parameter(profile, "sphere_radius", math.nan)
            gap = math.asin(math.sqrt(values[2]))
            near_pole = math.pi / 2.0 - gap / 2.0
            normalized_y = {
                "ortho": math.sin(near_pole),
                "gnom": math.tan(near_pole),
                "aeqd": near_pole,
            }[family]
            self.assertFalse(
                azimuthal._azimuthal_inverse_within_implementation_limits(
                    inverse_pair,
                    0.0,
                    radius * normalized_y,
                    0.0,
                    math.degrees(near_pole),
                )
            )

    def test_planned_unsupported_is_partial_but_supported_unsupported_fails(self):
        pair_result = {
            "result": "unsupported",
            "source": "EPSG:4326",
            "target": "TEST:1",
            "rows": 0,
            "comparison_rows": 0,
            "errors": [],
        }
        planned = {"scope": "port-target-only", "status": "planned"}
        implemented = {"scope": "supported", "status": "implemented"}
        self.assertEqual(
            evaluate._aggregate_direction(planned, [pair_result])["result"],
            "unsupported",
        )
        self.assertEqual(
            evaluate._aggregate_direction(implemented, [pair_result])["result"],
            "fail",
        )


if __name__ == "__main__":
    unittest.main()
