# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GPU final-correction validity and input/returned-ownership checks.

Analytic arrays enter through the correction path's supplied geometry/LUT
provider boundaries. Actual native radiative normalization, corrections and
encoding run; no GPU implementation is replaced. No physical/LUT truth claim.
"""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from operation import _Operation


def expected_plane(toa, status, bitmap, domain):
    """Scalar oracle: nonzero input status wins, otherwise missing data is code 2."""
    flags = np.unpackbits(bitmap, bitorder="little")
    surface = np.full(toa.shape, np.nan, np.float32)
    codes = status.copy()
    encoded = np.zeros(toa.shape, np.uint16)
    for index, at in enumerate(np.ndindex(toa.shape)):
        good = status[at] == 0 and bool(flags[index]) and bool(domain[at]) and math.isfinite(toa[at])
        flags[index] = int(good)
        if good:
            surface[at] = toa[at]
            encoded[at] = max(1, min(65535, round(float(toa[at])*10000 + 1000)))
        elif status[at] == 0:
            codes[at] = 2
    return surface, codes, np.packbits(flags, bitorder="little"), encoded


class GeometryInputs:
    def __init__(self, fields, cosine, sky, view):
        self.fields, self.cosine, self.sky, self.view = fields, cosine, sky, view

    def for_band(self, band):
        return self.fields

    def coordinates(self, band):
        return {"solar_zenith_deg": self.fields.solar_zenith,
                "relative_azimuth_deg": self.fields.relative_azimuth,
                "view_zenith_deg": self.view, "elevation_km": self.fields.elevation_km}

    def terrain(self, band):
        return self.cosine, self.sky


class TermsInputs:
    """Injected input provider; native corrections consume the returned real terms."""

    def __init__(self, band, fields, stream):
        self.band, self.fields, self.stream = band, fields, stream
        self.provenance = "analytic identity radiative inputs"

    def borrow(self, configuration, *, observed):
        if configuration["calibration"]["band"] != self.band:
            raise AssertionError("Wrong requested band")
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        pass

    def sample(self, *, out, stream, **coordinates):
        import cupy as cp
        from cugeo.raster.extensions.sentinel2.surface_reflectance import RadiativeTerms

        if stream != self.stream.ptr:
            raise AssertionError("Wrong provider stream")
        for target, source in zip(out, self.fields, strict=True):
            cp.copyto(target, source)
        return RadiativeTerms(self.band, *out, self.provenance)


class CorrectionValidityChecks(unittest.TestCase):
    def setUp(self):
        import cupy as cp

        self.cp = cp
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.addCleanup(self.stream.synchronize)

    def assert_plane(self, result, expected):
        surface, status, bits = (result[name].get(stream=self.stream) for name in ("surface", "status", "validity"))
        np.testing.assert_array_equal(np.isfinite(surface), status == 0, err_msg="finite/status invariant")
        np.testing.assert_array_equal(np.unpackbits(bits, bitorder="little")[:surface.size].reshape(surface.shape),
                                      status == 0, err_msg="bitmap/status invariant")
        np.testing.assert_array_equal(status, expected[1], strict=True)
        np.testing.assert_array_equal(np.unpackbits(bits, bitorder="little")[:surface.size],
                                      np.unpackbits(expected[2], bitorder="little")[:surface.size], strict=True)
        np.testing.assert_allclose(surface, expected[0], rtol=0, atol=2e-7, equal_nan=True)
        self.assertTrue(np.isnan(surface[status != 0]).all())
        if "encoded" in result:
            np.testing.assert_array_equal(result["encoded"].get(stream=self.stream), expected[3], strict=True)

    def test_public_correction_modes_demands_and_cached_inputs(self):
        import run as pipeline
        from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceGeometryFields

        cp, shape = self.cp, (5, 7)
        host_status = np.zeros(shape, np.uint8)
        host_status[4, :5] = np.arange(1, 6, dtype=np.uint8)
        live = (host_status == 0).astype(np.uint8)
        live[4, 6] = 0
        host_bits = np.packbits(live, bitorder="little")
        host_bits[-1] |= np.uint8(0xa8)
        radiative = [np.full(shape, v, np.float32) for v in (0, 0, 1000, 1, 0, 0)]
        radiative[0][0, :3] = (np.nan, np.inf, -np.inf)
        solar, cosine = np.zeros(shape, np.float32), np.ones(shape, np.float32)
        solar[1, 5] = np.nan
        cosine[2, :2] = (np.nan, np.inf)
        base_domain = np.isfinite(radiative[0]) & np.isfinite(solar)
        with self.stream, _Operation(self.stream) as operation:
            fields = SurfaceGeometryFields(cp.asarray(solar), *(cp.zeros(shape, cp.float32) for _ in range(5)))
            geometry = GeometryInputs(fields, cp.asarray(cosine), cp.ones(shape, cp.float32), cp.zeros((1, 1), cp.float32))
            inputs = tuple(cp.asarray(v) for v in radiative)
            planes, sources = {}, {}
            for mode, value in (("nearest", .125), ("bilinear", .25)):
                toa = np.full(shape, value, np.float32)
                toa[1, :2] = (-.125, 1.5)
                toa[3, 3:6] = (np.inf, -np.inf, np.nan)
                sources[mode] = toa
                planes[mode] = {"toa": cp.asarray(toa), "status": cp.asarray(host_status), "validity": cp.asarray(host_bits)}
            snapshots = [(array, array.get(stream=self.stream)) for array in
                         (*inputs, *fields._arrays(), geometry.cosine, geometry.sky, geometry.view,
                          *(a for plane in planes.values() for a in plane.values()))]
            kept = []
            for band in ("B04", "B8A", "B12"):
                provider = TermsInputs(band, inputs, self.stream)
                configuration = {"destination": {"height": 5, "width": 7, "transform": [0, 20, 0, 0, 0, -20]},
                                 "calibration": {"band": band, "solar_irradiance": 1000}}
                for correction in ("flat", "terrain", "adjacency", "sequential", "weak-brdf"):
                    for encoded in (False, True):
                        for diagnostics in (False, True):
                            with self.subTest(band=band, correction=correction, encoded=encoded, diagnostics=diagnostics):
                                demand = pipeline.OutputDemand(materializations=("surface", "encoded") if encoded else ("surface",),
                                                               diagnostics=diagnostics)
                                results, _ = pipeline.correct_planes(
                                    configuration, planes, visibility=cp.full((1, 1), 40, cp.float32),
                                    correction=correction, stream=self.stream, geometry=geometry,
                                    output_demand=demand, observed=pipeline.operations(), lut_resources=provider, operation=operation)
                                self.stream.synchronize()
                                domain = base_domain if correction == "flat" else base_domain & np.isfinite(cosine)
                                self.assertEqual(set(results), {"nearest", "bilinear"})
                                for mode, result in results.items():
                                    expected = expected_plane(sources[mode], host_status, host_bits, domain)
                                    self.assert_plane(result, expected)
                                    self.assertNotEqual(result["status"].data.ptr, planes[mode]["status"].data.ptr)
                                    self.assertNotEqual(result["validity"].data.ptr, planes[mode]["validity"].data.ptr)
                                    required = {"surface", "status", "validity"}
                                    if encoded:
                                        required.add("encoded")
                                    if diagnostics:
                                        required.update(planes[mode])
                                        required.update(("solar_zenith", "relative_azimuth", "grid_solar_azimuth",
                                                         "elevation_m", "elevation_km"))
                                    self.assertEqual(set(result), required)
                                    kept.append((result, expected))
            for array, expected in snapshots:
                np.testing.assert_array_equal(array.get(stream=self.stream), expected, strict=True)
        del provider, geometry, planes, inputs, fields, snapshots
        gc.collect()
        for result, expected in kept:
            self.assert_plane(result, expected)

    def test_owned_final_plane_normalizes_nonfinite_and_bitmap_tail(self):
        from run import _finalize_correction

        cp = self.cp
        for size in (1, 8, 27, 35):
            with self.subTest(size=size), self.stream, _Operation(self.stream) as operation:
                original = np.resize(np.array([.125, np.nan, np.inf, -np.inf], np.float32), size).reshape(1, size)
                status = np.zeros((1, size), np.uint8)
                if size > 1:
                    status[0, -1] = 3
                flags = np.ones(size, np.uint8)
                flags[0] = 0
                bits = np.packbits(flags, bitorder="little")
                if size % 8:
                    bits[-1] |= np.uint8(0xff ^ ((1 << (size % 8)) - 1))
                plane = {"status": cp.asarray(status), "validity": cp.asarray(bits), "toa": cp.asarray(original)}
                result = _finalize_correction(plane, cp.asarray(original), self.stream, operation)
                self.stream.synchronize()
                self.assert_plane(result, expected_plane(original, status, bits, np.ones(original.shape, bool)))
                np.testing.assert_array_equal(plane["status"].get(stream=self.stream), status, strict=True)
                np.testing.assert_array_equal(plane["validity"].get(stream=self.stream), bits, strict=True)
                np.testing.assert_array_equal(plane["toa"].get(stream=self.stream), original, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gpu-run", type=Path, default=os.environ.get("CUGEO_GPU_RUN"))
    args = parser.parse_args()
    if args.report.exists() or args.gpu_run is None:
        parser.error("Fresh report and explicit admission executable required")
    loader = unittest.TestLoader()
    suite = (loader.loadTestsFromNames(args.cases, CorrectionValidityChecks) if args.cases
             else loader.loadTestsFromTestCase(CorrectionValidityChecks))
    if loader.errors or not suite.countTestCases():
        parser.error("No runnable checks or unknown case")
    subprocess.run([sys.executable, str(args.gpu_run), "--held", "--exclusive"], check=True)
    source = Path(__file__)
    report = {"passed": False, "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (source, source.with_name("run.py"))}, "native": {}}
    try:
        import cupy as cp
        import run as pipeline

        report["software"] = {"python": sys.version, "numpy": np.__version__, "cupy": cp.__version__}
        report["pipeline_source_sha256"] = pipeline.source_hashes()
        for key in ("CUGEO_RASTER_LIBRARY", "CUGEO_PROJ_LIBRARY"):
            path = Path(os.environ[key]).resolve(strict=True)
            report["native"][key] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        report.update(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped))
        report["passed"] = result.wasSuccessful() and bool(result.testsRun) and not result.skipped
        return 0 if report["passed"] else 1
    except (ImportError, FileNotFoundError) as error:
        report["skip"] = str(error)
        print(f"SKIP {error}", file=sys.stderr)
        return 77
    finally:
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
