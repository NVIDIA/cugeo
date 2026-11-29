# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU solar controls on explicit real L1B inputs against ERFA 2.0.1.

No CUDA execution or chip qualification. Expected dates come from raw XML;
expected velocities are central differences of independent ERFA positions.
"""

import argparse
from contextlib import contextmanager
import ctypes as C
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

NATIVE = Path(__file__).resolve().parents[1] / "native_ortho"
sys.path.insert(0, str(NATIVE))
from physical.bands import band as band_info
from physical.config import GridSteps, PhysicalConfiguration, PhysicalParameters
from physical.errors import Sen2VMInputError
from physical.model import PhysicalModel
from physical.native import Error
from physical.product import product_from_paths
from physical_native_host_tests import HostView
from physical_native.math.build_erfa import SHA256 as ERFA_SOURCE_SHA256
from _solar import _SolarSampling

OMEGA = 2 * np.pi * 1.00273781191135448 / 86400
DIFFERENCE_STEP = .25


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Reference:
    def __init__(self, prefix, output):
        receipt = json.loads((prefix / "BUILD.json").read_text())
        archive = prefix / "lib/liberfa.a"
        assert receipt["source_sha256"] == ERFA_SOURCE_SHA256
        assert receipt["erfa_version"] == "2.0.1"
        assert receipt["library_sha256"] == digest(archive)
        shared = output / "libreference_erfa.so"
        self.command = ["cc", "-shared", "-o", str(shared), "-Wl,--whole-archive",
                        str(archive), "-Wl,--no-whole-archive", "-lm"]
        subprocess.run(self.command, check=True)
        self.lib = C.CDLL(str(shared))
        ptr = C.POINTER(C.c_double)
        for name, args, result in (
            ("eraCal2jd", [C.c_int] * 3 + [ptr, ptr], C.c_int),
            ("eraEpv00", [C.c_double] * 2 + [ptr, ptr], C.c_int),
            ("eraC2t06a", [C.c_double] * 6 + [ptr], None),
        ):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, result
        self.identity = dict(receipt_sha256=digest(prefix / "BUILD.json"),
                             archive_sha256=digest(archive), shared_sha256=digest(shared))

    def position(self, date, seconds, iers):
        return self.ephemeris(date, seconds, iers)[0]

    def ephemeris(self, date, seconds, iers):
        a, b = C.c_double(), C.c_double()
        assert self.lib.eraCal2jd(date.year, date.month, date.day, C.byref(a), C.byref(b)) == 0
        day = a.value + b.value
        tt = (date.hour * 3600 + date.minute * 60 + date.second
                        + date.microsecond / 1e6 + seconds + 19 + 32.184) / 86400
        ut1_utc, gps_utc, xp, yp = iers
        ut = tt + (ut1_utc - gps_utc - 19 - 32.184) / 86400
        helio, bary, rotation = (C.c_double * 6)(), (C.c_double * 6)(), (C.c_double * 9)()
        assert self.lib.eraEpv00(day, tt, helio, bary) == 0
        self.lib.eraC2t06a(day, tt, day, ut, xp, yp, rotation)
        matrix = np.array(rotation).reshape(3, 3)
        return (matrix @ (-np.array(helio[:3]) * 149597870700.),
                matrix @ (-np.array(helio[3:]) * 149597870700. / 86400))

    def derivative(self, date, seconds, iers):
        return (self.position(date, seconds + DIFFERENCE_STEP, iers)
                - self.position(date, seconds - DIFFERENCE_STEP, iers)) / (2 * DIFFERENCE_STEP)

    def velocity_allowance(self, date, seconds, iers, position):
        """Bound ITRS-z spin error using only independent ERFA/XML inputs.

        Constant polar tilt rotates the zero-pole derivative without changing
        its norm. The spin-axis difference contributes at most omega*|r|*|pole|.
        Zero-pole ERFA residual includes slow frame rates and central-difference
        error; 64 eps*|r|/h allows roundoff in the rotated position differences.
        """
        zero_pole = (*iers[:2], 0., 0.)
        p, orbital = self.ephemeris(date, seconds, zero_pole)
        nominal = orbital + np.cross(p, [0., 0., OMEGA])
        radius = float(np.linalg.norm(position))
        tilt = OMEGA * radius * np.hypot(*iers[2:])
        residual = float(np.linalg.norm(nominal - self.derivative(date, seconds, zero_pole)))
        roundoff = 64 * np.finfo(np.float64).eps * radius / DIFFERENCE_STEP
        return dict(tilt_m_s=float(tilt), residual_m_s=residual, roundoff_m_s=roundoff,
                    total_m_s=float(tilt + residual + roundoff))


def compare_solar_state(actual, expected, bound, *, delta=None):
    """Compare velocity in m/s, or linearized positions in m at elapsed seconds."""
    tolerance = bound if delta is None else 2 + bound * float(np.max(np.abs(delta)))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance,
                               err_msg="ERFA solar state/linear approximation")


def check_velocity_allowance(reference):
    """Bounded axis-tilt controls against full ERFA time differences."""
    date = datetime(2026, 9, 27, 10, 0, 18)  # GPS timestamp for 10:00 UTC.
    records = []
    for pole in ((0., 0.), (.1784, .3266), (.25, .45)):
        iers = (-.01786, 18., *np.deg2rad(np.array(pole) / 3600))
        position, orbital = reference.ephemeris(date, 0., iers)
        nominal = orbital + np.cross(position, [0., 0., OMEGA])
        derivative = reference.derivative(date, 0., iers)
        allowance = reference.velocity_allowance(date, 0., iers, position)
        compare_solar_state(nominal, derivative, allowance["total_m_s"])
        compare_solar_state(position + nominal, position + derivative,
                            allowance["total_m_s"], delta=1.)
        records.append(dict(pole_arcsec=pole, allowance=allowance,
                            max_component_error_m_s=float(np.max(np.abs(nominal - derivative)))))
    assert records[-1]["max_component_error_m_s"] > 22, "counterexample must reject fixed 20 m/s and 22 m"
    return records


def metadata(path, bands, detector):
    root = ET.parse(path).getroot()
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    def scalar(tag):
        return float(root.findtext(".//" + tag))
    iers = (scalar("UT1_UTC"), scalar("GPS_TIME_UTC"),
            np.deg2rad(scalar("POLE_U_ANGLE") / 3600),
            np.deg2rad(scalar("POLE_V_ANGLE") / 3600))
    timing = {}
    for band in bands:
        info = band_info(band)
        stamp = root.find(f'.//Band_Time_Stamp[@bandId="{info.index}"]/Detector[@detectorId="{detector}"]')
        assert stamp is not None, (band, detector, "missing independent timestamp")
        line = int(stamp.findtext("REFERENCE_LINE"))
        reference = 1 if line in (0, 1) else line * 10 / info.resolution
        timing[band] = (datetime.fromisoformat(stamp.findtext("GPS_TIME").removesuffix("Z")),
                        reference, scalar("LINE_PERIOD") * info.resolution / 10000)
    return timing, iers


def expect_invalid(action, exception=Sen2VMInputError):
    try:
        action()
    except exception as error:
        if exception is Sen2VMInputError:
            assert error.status == 1, (type(error), getattr(error, "status", None))
    else:
        raise AssertionError("invalid solar input accepted")


class CountedPhysicalModel(PhysicalModel):
    """Count explicit provider submissions while delegating to the real model."""

    @contextmanager
    def solar_calls(self):
        """Record submissions required by _SolarSampling's shared-state contract."""
        calls = []
        self._solar_submissions = calls
        try:
            yield calls
        finally:
            self._solar_submissions = None

    def sun_state(self, band_name, detector, *, line):
        calls = getattr(self, "_solar_submissions", None)
        if calls is not None:
            calls.append("sun_state")
        return super().sun_state(band_name, detector, line=line)

    def sun_vectors(self, band_name, detector, *, lines=None):
        calls = getattr(self, "_solar_submissions", None)
        if calls is not None:
            calls.append("sun_vectors")
        return super().sun_vectors(band_name, detector, lines=lines)


def invalid_inputs(model, band, detector, line):
    for lines in ([], [np.nan], [np.inf], [[line]]):
        expect_invalid(lambda: model.sun_vectors(band, detector, lines=lines), ValueError)
    for bad in (-1e12, 1e12, np.nan, np.inf):
        expect_invalid(lambda: model.sun_state(band, detector, line=bad))
        if np.isfinite(bad):
            expect_invalid(lambda: model.sun_vectors(band, detector, lines=[bad]))
    output, lines = np.empty(9), np.array([line])
    ptr = lambda array: array.ctypes.data_as(C.POINTER(C.c_double))
    prefix = (model._owner, band.encode(), detector.encode())
    for source, length, target, count in (
        (None, 1, ptr(output), 3), (ptr(lines), 0, ptr(output), 3),
        (ptr(lines), 1, ptr(output), 2), (ptr(lines), 1, None, 3),
        (None, 0, ptr(output), 3),
    ):
        expect_invalid(lambda: model._native.call("sun_vectors", *prefix, source, length, target, count))
    for target, count in ((None, 6), (ptr(output), 5)):
        expect_invalid(lambda: model._native.call("sun_state", *prefix, line, target, count))
    for bad in (np.nan, np.inf, 1e12):
        values = np.array([bad])
        expect_invalid(lambda: model._native.call("sun_vectors", *prefix, ptr(values), 1, ptr(output), 3))
    expect_invalid(lambda: model.sun_state("B99", detector, line=line))


def check(configurations, step, reference, negative):
    paths = configurations[0]["paths"]
    bands = tuple(c["calibration"]["band"] for c in configurations)
    assert len(bands) > 1 and len(set(bands)) == len(bands)
    assert all(all(c["paths"][k] == paths[k] for k in ("granule", "datastrip", "gipp", "dem", "geoid"))
               for c in configurations)
    product = product_from_paths(Path(paths["granule"]), Path(paths["datastrip"]))
    config = PhysicalConfiguration(l1b_product=product.root, gipp_folder=Path(paths["gipp"]),
        dem=Path(paths["dem"]), geoid=Path(paths["geoid"]),
        steps=GridSteps(bands_10m=step, bands_20m=step, bands_60m=step))
    metrics = []
    with CountedPhysicalModel.open(config, product=product) as model:
        assert len(model.product.granules) == 1
        detector = model.product.granules[0].detector.removeprefix("D")
        model.plan(PhysicalParameters(bands=bands, detectors=(detector,)))
        timing, iers = metadata(paths["datastrip"], bands, detector)
        native = model._native
        host_view = native.lib.cugeo_local_physical_host_view
        host_view.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(HostView), C.POINTER(Error)]
        host_view.restype = C.c_int32
        anchor = min(bands, key=lambda b: (band_info(b).resolution, b))
        anchor_detail = model._plan._details[(anchor, detector)]
        anchor_date, anchor_ref, anchor_period = timing[anchor]
        rows_by_band, expected = {}, {}
        for band in bands:
            view = HostView()
            native.call("host_view", model._owner, band.encode(), detector.encode(), C.byref(view))
            lines = np.ctypeslib.as_array(view.sensor_lines, shape=(view.row_count,)).copy()
            assert len(lines) > 1
            d = model._plan._details[(band, detector)]
            labels = d["line_offset"] + (d["first_row"] + np.arange(d["shape"][0]) + .5) * d["step"] + .5
            np.testing.assert_array_equal(lines, labels)
            date, ref, period = timing[band]
            origin, native_ref, native_period = d["solar_line_timing"]
            assert ref == native_ref and abs(period - native_period) < 1e-15
            anchor_origin = anchor_detail["solar_line_timing"][0]
            assert abs((origin - anchor_origin) - ((date - anchor_date).total_seconds()
                       + (period - anchor_period) / 2)) < 1e-9, "per-band origin"
            oracle = np.array([reference.position(date, (line - ref + .5) * period, iers) for line in lines])
            if negative:
                oracle[0, 0] += 1000
            planned = model.sun_vectors(band, detector)
            # physical.h promises requested order, including repeated lines.
            np.testing.assert_array_equal(planned, model.sun_vectors(band, detector, lines=lines))
            np.testing.assert_allclose(planned, oracle, rtol=0, atol=2, err_msg="per-row ERFA metres")
            indices = [len(lines) - 1, 0, 0]
            np.testing.assert_allclose(model.sun_vectors(band, detector, lines=lines[indices]),
                                       oracle[indices], rtol=0, atol=2)
            rows_by_band[band], expected[band] = lines, oracle
        assert len({timing[b][0] for b in bands}) > 1, "different band origins required"
        midpoint = (rows_by_band[anchor][0] + rows_by_band[anchor][-1]) / 2
        seconds = (midpoint - anchor_ref + .5) * anchor_period
        p0 = reference.position(anchor_date, seconds, iers)
        velocity = reference.derivative(anchor_date, seconds, iers)
        allowance = reference.velocity_allowance(anchor_date, seconds, iers, p0)
        velocity_bound = allowance["total_m_s"]
        state = model.sun_state(anchor, detector, line=midpoint)
        np.testing.assert_allclose(state[0], p0, rtol=0, atol=2)
        compare_solar_state(state[1], velocity, velocity_bound)
        invalid_inputs(model, anchor, detector, midpoint)
        for policy in (None, "granule-midpoint", "granule-linear"):
            receipt = {}
            args = () if policy is None else (policy,)
            sampler = _SolarSampling(model, bands, detector, *args, receipt=receipt)
            with model.solar_calls() as calls:
                for band in (*reversed(bands), bands[0]):
                    actual = sampler.vectors(band)
                    lines = rows_by_band[band]
                    date, ref, period = timing[band]
                    delta = ((date - anchor_date).total_seconds() - seconds
                             + (lines - ref + .5) * period)
                    target = expected[band] if policy is None else np.broadcast_to(p0, (len(lines), 3))
                    if policy == "granule-linear":
                        target = p0 + delta[:, None] * velocity
                        assert actual.flags.owndata
                    elif policy == "granule-midpoint":
                        assert not actual.flags.writeable
                    else:
                        np.testing.assert_array_equal(actual, model.sun_vectors(band, detector))
                    assert actual.dtype == np.float64 and actual.shape == target.shape
                    if policy == "granule-linear":
                        compare_solar_state(actual, target, velocity_bound, delta=delta)
                    else:
                        np.testing.assert_allclose(actual, target, rtol=0, atol=2,
                                                   err_msg=f"{policy or 'row'} {band} ERFA")
                    oracle = expected[band]
                    angle = np.linalg.norm(np.cross(actual, oracle), axis=1) / (np.linalg.norm(actual, axis=1) * np.linalg.norm(oracle, axis=1))
                    distance = np.abs(np.linalg.norm(actual, axis=1) / np.linalg.norm(oracle, axis=1) - 1)
                    metrics.append(dict(policy=policy or "row", band=band, rows=len(lines),
                        angle_rad=float(np.max(angle)), relative_distance=float(np.max(distance))))
            if policy is not None:
                assert calls == (["sun_state"] if policy == "granule-linear" else ["sun_vectors"]), calls
                assert receipt["solar_sampling"] == dict(policy=policy, band=anchor, line=midpoint)
        assert metrics
    # The helper returns host values whose storage survives model closure.
    assert np.isfinite(actual).all()
    return dict(granule=paths["granule"], step=step, metrics=metrics,
                velocity_allowance=allowance,
                state_velocity_error_m_s=float(np.max(np.abs(state[1] - velocity))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True,
                        help="Prepared band input.json; all inputs must share one granule")
    parser.add_argument("--grid-step", type=float, action="append", help="Repeat for multiple lattices; default 1 and 64")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--erfa-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh evidence directory")
    parser.add_argument("--negative", action="store_true", help="Corrupt one independent expected position; must fail")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["CUGEO_PHYSICAL_MODEL_LIBRARY"] = str(args.library.resolve(strict=True))
    reference = Reference(args.erfa_prefix.resolve(), args.output)
    allowance_controls = check_velocity_allowance(reference)
    configurations = [json.loads(path.read_text()) for path in args.input]
    results = [check(configurations, step, reference, args.negative) for step in (args.grid_step or (1., 64.))]
    assert results
    report = dict(tier="on-demand", results=results, reference=reference.identity,
        velocity_allowance_controls=allowance_controls,
        reference_link_command=reference.command, library_sha256=digest(args.library),
        inputs={str(path): digest(path) for path in args.input},
        datastrip_sha256=digest(configurations[0]["paths"]["datastrip"]),
        source_sha256={str(path): digest(path) for path in
                       (Path(__file__), Path(__file__).with_name("_solar.py"),
                        NATIVE / "physical/model.py", NATIVE / "physical/native.py")},
        scope="CPU solar only; no grids, chip origins, masks, DN acceptance or GPU execution")
    (args.output / "RESULT.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(passed=True, lattices=len(results),
                         band_policy_checks=sum(len(r["metrics"]) for r in results))))


if __name__ == "__main__":
    main()
