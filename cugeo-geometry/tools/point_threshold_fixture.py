# /// script
# requires-python = ">=3.12"
# dependencies = ["mpmath==1.4.1"]
# ///
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check mathematical Point thresholds and seal authored native observations.

The independent model uses 120 and 240 decimal digits. The native capture is
external. Offline verification regenerates the model and checks raw input
identity and the native build identity without running a reference engine.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import re
import struct

import manifest_cases
import oracle_manifest

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "backends/cuda/tests/sdk/point-within"


def pairs():
    result = []
    def add(name, a, b, analytic=False):
        result.append((name, a, b, analytic))
    add("identity", (0., -0.), (-0., 0.), True)
    add("north-pole-identity", (17., 90.), (-165., 90.), True)
    add("south-pole-identity", (17., -90.), (-165., -90.), True)
    add("dateline-identity", (180., 43.), (-180., 43.), True)
    add("antipodes", (0., 0.), (180., 0.))
    add("oblique-antipodes", (21., 37.), (-159., -37.))
    add("opposite-poles", (45., 90.), (-150., -90.))
    add("dateline-close", (math.nextafter(180., 0.), 20.), (-180., 20.))
    add("polar-close", (0., math.nextafter(90., 0.)), (179., math.nextafter(90., 0.)))
    for exponent in (-1074, -1070, -1030, -1022, -800, -600, -500, -350, -320, -200, -100, -53, -20):
        angle = math.ldexp(1., exponent)
        add(f"equator-{exponent}", (0., 0.), (angle, 0.), True)
        add(f"meridian-{exponent}", (0., 0.), (0., angle), True)
        add(f"oblique-{exponent}", (angle, 0.), (0., angle))
        add(f"polar-east-{exponent}", (0., 89.9999999999), (angle, 89.9999999999))
    rng = random.Random(3212456)
    for i in range(24):
        a = (rng.uniform(-180, 180), rng.uniform(-85, 85))
        b = (rng.uniform(-180, 180), rng.uniform(-85, 85))
        epsilon = 10 ** rng.uniform(-12, -2)
        add(f"global-{i}", a, b)
        add(f"close-{i}", a, (math.remainder(a[0] + epsilon, 360), a[1] - epsilon))
        add(f"antipodal-{i}", a, (math.remainder(a[0] + 180 - epsilon, 360), -a[1] + epsilon))
    for index, separation in enumerate((
        "0x1.6de1c1a091a44p+1", "0x1.6de1c1a091a44p-199", "0x1.6de1c1a091a44p-699",
        "0x1.14b7c1ad6807bp+3", "0x1.14b7c1ad6807bp-197", "0x1.14b7c1ad6807bp-697",
    )):
        angle = float.fromhex(separation)
        add(f"close-equator-{index}", (0., 0.), (angle, 0.), True)
        add(f"close-meridian-{index}", (0., 0.), (0., angle))
    add("polar-meridian", (11., 88.), (11., 89.75), True)
    add("south-polar-meridian", (-37., -70.), (-37., -89.8), True)
    add("polar-antipodes", (0., 90.), (0., -90.), True)
    add("over-north-pole", (12., 75.), (-168., 69.), True)
    add("over-south-pole", (-179., -80.), (1., -83.), True)
    return result


def authored():
    base = pairs()
    for name, a, b, analytic in base:
        yield name, a, b, True
        if analytic:
            yield name, a, b, False
    for name, a, b, analytic in base:
        if not analytic:
            yield name, a, b, False
    result = []
    def add(name, a, b):
        result.append((name, a, b))
    for name, a, b in (
        ("meridian-mild", (1., -64.), (1., 12.)),
        ("meridian-close", (20., 46.), (20., math.nextafter(46., math.inf))),
        ("opposite-north", (0., 12.), (180., 25.)),
        ("opposite-south", (0., -12.), (180., -25.)),
        ("equal-latitude", (0., -30.), (2., -30.)),
        ("equal-latitude-wide", (0., -30.), (179., -30.)),
        ("opposite-latitude", (0., -30.), (179.5, 30.)),
        ("equator-cut-low", (0., 0.), (179.3964940803454, 0.)),
        ("equator-cut-high", (0., 0.), (179.39649408034546, 0.)),
        ("mild", (1., 1.), (1.5, 2.)),
        ("close-oblique", (33., 44.), (33.000000000001, 44.000000000001)),
    ):
        add(name, a, b)
        add(name + "-reflected", (-a[0], -a[1]), (-b[0], -b[1]))
    for latitude in (-89.9999999999, -60., -20., 35., 89.9999999999):
        for exponent in (-1074, -1050, -1022, -800, -500, -100, -60):
            add(f"local-{latitude}-{exponent}", (0., latitude), (math.ldexp(1., exponent), latitude))
    for span in (179.4, 179.5, 179.9, 179.999999):
        add(f"wide-equator-{span}", (0., 0.), (span, 0.))
        add(f"wide-equator-{span}-reflected", (-0., -0.), (-span, -0.))
    for name, a, b in result:
        yield name, a, b, True
        yield name, a, b, False


def names():
    return [name + ("-sphere" if sphere else "-ellipsoid") for name, _, _, sphere in authored()]


def manifest_sets():
    return {DIRECTORY: {"cases": names()}}


def sphere_distance(a, b):
    import mpmath as mp

    x, y, u, v = map(mp.mpf, (*a, *b))
    lon = abs(u - x)
    if lon > 180:
        lon = 360 - lon
    if y == v and (lon == 0 or abs(y) == 90):
        return mp.mpf(0)
    radians = mp.pi / 180
    major = mp.mpf(6378137)
    f = 1 / mp.mpf("298.257223563")
    cosines = mp.cos(y * radians) * mp.cos(v * radians)
    near = mp.sin((y - v) * radians / 2) ** 2 + cosines * mp.sin(lon * radians / 2) ** 2
    far = mp.sin((y + v) * radians / 2) ** 2 + cosines * mp.sin((180 - lon) * radians / 2) ** 2
    return 2 * major * (1 - f / 3) * mp.atan2(mp.sqrt(max(near, 0)), mp.sqrt(max(far, 0)))


def render():
    import mpmath as mp
    import point_threshold_model

    records, rows = [], []
    with mp.workdps(120):
        for name, a, b, sphere in authored():
            model = (lambda: (sphere_distance(a, b),) * 2) if sphere else (lambda: point_threshold_model.ellipsoid(a, b))
            low, high = model()
            with mp.workdps(240):
                higher_low, higher_high = model()
            first = float(high)
            if mp.mpf(first) < high:
                first = math.nextafter(first, math.inf)
            radii = {0., first, math.nextafter(first, math.inf),
                     max(0., math.nextafter(first, -math.inf)),
                     first * .98, first * 1.02, math.ulp(0.), float.fromhex("0x1.fffffffffffffp1023")}
            if name == "polar-antipodes":
                radii.update((20000000., math.nextafter(21000000., 0.), 21000000.))
            if name in ("wide-equator-179.5", "wide-equator-179.5-reflected"):
                radii.add(19981000.)
            for radius in sorted(radii):
                answer = mp.mpf(radius) >= high
                if not answer and not mp.mpf(radius) < low:
                    raise ValueError(f"model enclosure straddles radius: {name} at {radius.hex()}")
                with mp.workdps(240):
                    if (mp.mpf(radius) >= higher_high) != answer or (not answer and not mp.mpf(radius) < higher_low):
                        raise ValueError(f"precision disagreement: {name} at {radius.hex()}")
                for left, right in ((a, b), (b, a)):
                    fields = [n.hex() for n in (*left, *right, radius)]
                    rows.append("\t".join(fields + [str(int(sphere)), str(int(answer)), "1"]))
                    records.append({"case": name + ("-sphere" if sphere else "-ellipsoid"),
                                    "a": list(left), "b": list(right), "radius": radius.hex(),
                                    "distance_m": mp.nstr(high, 105), "within": bool(answer),
                                    "require_decision": True})
    header = "# Generated by tools/point_threshold_fixture.py; mathematical Boolean, no radius epsilon.\n"
    return {"rows.tsv": (header + "\n".join(rows) + "\n").encode(),
            "model.jsonl": ("".join(json.dumps(row, sort_keys=True) + "\n" for row in records)).encode()}


def bounds_tsv(model):
    rows = ["# Generated from the model rows at the largest finite radius: Point endpoints and distance in meters."]
    for record in model:
        if not record["case"].endswith("-ellipsoid") or record["radius"] != "0x1.fffffffffffffp+1023":
            continue
        coordinates = [value.hex() for value in (*record["a"], *record["b"])]
        rows.append("\t".join([*coordinates, record["distance_m"]]))
    if len(rows) == 1:
        raise ValueError("no independent WGS84 Point enclosures")
    return ("\n".join(rows) + "\n").encode()


def proof_constants():
    # Machin's identity with exact rational alternating-series bounds.
    def atan_inverse(q):
        total = Fraction(0)
        for k in range(160):
            total += Fraction((-1) ** k, (2 * k + 1) * q ** (2 * k + 1))
        error = Fraction(1, 321 * q ** 321)
        return total, total + error
    a, b = atan_inverse(5), atan_inverse(239)
    pi = (16 * a[0] - 4 * b[1], 16 * a[1] - 4 * b[0])
    flattening = Fraction(10 ** 9, 298257223563)
    mean = 6378137 * (1 - flattening / 3)
    source = (ROOT / "backends/cuda/src/geometry/point_within.cuh").read_text()
    cutoff = Fraction(re.search(r"if \(radius >= ([0-9.]+)\)", source)[1])
    for result, rounding, bound in (("inner", "rd", "upper"), ("outer", "ru", "lower")):
        ratio = re.search(rf"{result} = __ddiv_{rounding}\(__dmul_{rounding}\(radius, ([0-9.]+)\), ([0-9.]+)\)", source)
        multiplier, divisor = (Fraction(d) for d in ratio.groups())
        if bound == "upper":
            assert divisor / multiplier * mean >= 6378137 / (1 - flattening)
        else:
            assert divisor / multiplier * mean <= 6378137 * (1 - flattening) ** 2
    assert pi[1] * 6378137 / (1 - flattening) < cutoff
    source = (ROOT / "backends/cuda/src/geometry/point_threshold_numeric.cuh").read_text()
    targets = {"half_degrees": (pi[0] / 360, pi[1] / 360),
               "sphere_inverse_diameter": (1 / (2 * mean),) * 2,
               "sphere_maximum": (pi[0] * mean, pi[1] * mean), "radians_pi": pi}
    for name, (low, high) in targets.items():
        match = re.search(r"Ball " + name + r"\(\) \{\s*return \{\{([^,]+), ([^}]+)\}, ([^}]+)\}", source)
        if match is None:
            raise ValueError(f"missing numerical constant {name}")
        hi, lo, error = (Fraction(float.fromhex(x)) for x in match.groups())
        assert hi + lo - error <= low <= high <= hi + lo + error, name
    source = (ROOT / "backends/cuda/src/geometry/rounded_trig.cuh").read_text()
    block = source.split("DD sin_coefficient(int k)")[1].split("return {c[k][0], c[k][1]}")[0]
    coefficients = re.findall(r"\{([^,{}]+), ([^{}]+)\}", block)
    assert len(coefficients) == 16
    for k, pair in enumerate(coefficients):
        hi, lo = (float.fromhex(x) for x in pair)
        error = 0. if k == 0 else math.nextafter(lo, math.inf) - lo
        true = Fraction((-1) ** k, math.factorial(2 * k + 1))
        assert abs(Fraction(hi) + Fraction(lo) - true) <= Fraction(error), k
    block = source.split("DD cos_coefficient(int k)")[1].split("return {c[k][0], c[k][1]}")[0]
    coefficients = re.findall(r"\{([^,{}]+), ([^{}]+)\}", block)
    assert len(coefficients) == 16
    for k, pair in enumerate(coefficients):
        hi, lo = (float.fromhex(x) for x in pair)
        error = 0. if k < 2 else math.nextafter(lo, math.inf) - lo
        true = Fraction((-1) ** k, math.factorial(2 * k))
        assert abs(Fraction(hi) + Fraction(lo) - true) <= Fraction(error), k
    e2 = flattening * (2 - flattening)
    assert e2 < Fraction(1, 128)
    assert 6378137 * (1 - e2) > 6300000
    assert Fraction(6378137) / (1 - flattening) < 6400000
    assert Fraction(18, 128**17) / (1 - Fraction(1, 128))**2 < Fraction(1, 2**113)
    assert Fraction(1, 128**17) / (1 - Fraction(1, 128)) < Fraction(1, 2**118)
    assert math.factorial(32) > 2**117
    source = (ROOT / "backends/cuda/src/geometry/point_axis_threshold.cuh").read_text()
    scale = 1 << 256
    for name, radius in (("sphere_lower", mean), ("equator_lower", 6378137)):
        function = source.split(f"Words {name}()", 1)[1].split("}", 1)[0]
        words = re.findall(r"(0x[0-9a-f]+)ull", function)
        assert len(words) == 5
        floor = sum(int(word, 16) << (64 * i) for i, word in enumerate(words))
        lower, upper = Fraction(floor, scale), Fraction(floor + 1, scale)
        assert 2**16 < lower < pi[0] * radius / 180 <= pi[1] * radius / 180 < upper < 2**17
        # In this interval the radius/angle exponent difference is at least
        # -36. Two binary64 mantissas therefore give ratio denominator < 2^90.
        integer = lower.numerator // lower.denominator
        p, q, r, s = integer, 1, integer + 1, 1
        while q + s <= 1 << 90:
            middle = Fraction(p + r, q + s)
            if middle < lower:
                p, q = p + r, q + s
            elif middle > upper:
                r, s = p + r, q + s
            else:
                raise ValueError(f"{name} enclosure includes a possible binary64 ratio")
        assert r * q - p * s == 1 and Fraction(p, q) < lower < upper < Fraction(r, s)
    limit = float.fromhex(re.search(r"equator_limit = ([^;]+)", source)[1])
    exact_limit = 180 * (1 - flattening)
    assert Fraction(limit) < exact_limit < Fraction(math.nextafter(limit, math.inf))
    print("exact rational Machin, WGS84 metric bounds, constants, tail bounds and sine/cosine coefficients: PASS")


def metadata():
    import mpmath as mp

    return {"generator": "tools/point_threshold_fixture.py", "cases": names(),
            "independent_model": {"engine": "mpmath", "version": mp.__version__,
                                  "decimal_digits": [120, 240],
                                  "metric": "sphere half-angle, WGS84 analytic arcs, chord/parallel bounds and Gaussian-longitude elliptic inverse"}}


def ewkb(point):
    return struct.pack("<BII2d", 1, 0x20000001, 4326, *point).hex()


def native_sql(model):
    inputs = []
    for index, row in enumerate(model):
        left, right = ewkb(row["a"]), ewkb(row["b"])
        radius = float.fromhex(row["radius"])
        spheroid = "true" if row["case"].endswith("-ellipsoid") else "false"
        inputs.append(f"({index},ST_GeogFromWKB(decode('{left}','hex')),"
                      f"ST_GeogFromWKB(decode('{right}','hex')),'{radius!r}'::float8,{spheroid})")
    return """-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
CREATE FUNCTION pg_temp.capture_radius(a geography,b geography,r float8,s boolean)
RETURNS jsonb LANGUAGE plpgsql AS $$
BEGIN
  RETURN jsonb_build_object('state','00000','value',ST_DWithin(a,b,r,s));
EXCEPTION WHEN OTHERS THEN
  RETURN jsonb_build_object('state',SQLSTATE,'value',NULL);
END $$;
WITH inputs(i,a,b,r,s) AS (VALUES
""" + ",\n".join(inputs) + """
)
SELECT jsonb_build_object('ordinal',i,'a',encode(a::bytea,'hex'),'b',encode(b::bytea,'hex'),
                          'radius_bits',encode(float8send(r),'hex'),'spheroid',s,
                          'outcome',pg_temp.capture_radius(a,b,r,s))
FROM inputs ORDER BY i;
"""


def verify_native(model, capture):
    records = [json.loads(line) for line in capture.splitlines()]
    if len(records) != len(model):
        raise ValueError("native radius observation count differs from the authored inputs")
    for index, (authored, observed) in enumerate(zip(model, records)):
        bits = struct.pack(">d", float.fromhex(authored["radius"])).hex()
        spheroid = authored["case"].endswith("-ellipsoid")
        if (observed["ordinal"] != index or observed["a"] != ewkb(authored["a"])
                or observed["b"] != ewkb(authored["b"]) or observed["radius_bits"] != bits
                or observed["spheroid"] is not spheroid):
            raise ValueError(f"native radius observation {index} differs from its authored inputs")
        outcome = observed["outcome"]
        state, value = outcome["state"], outcome["value"]
        if (not re.fullmatch(r"[0-9A-Z]{5}", state)
                or (state == "00000" and type(value) is not bool)
                or (state != "00000" and value is not None)):
            raise ValueError(f"invalid native radius outcome {index}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "check", "proof", "render-native"))
    parser.add_argument("--native-capture", type=Path)
    parser.add_argument("--identity", type=Path)
    args = parser.parse_args()
    if args.command == "proof":
        proof_constants()
        return
    rendered = render()
    model = [json.loads(line) for line in rendered["model.jsonl"].splitlines()]
    sql = native_sql(model)
    if args.command == "render-native":
        print(sql, end="")
        return
    proof_constants()
    rendered["capture.sql"] = sql.encode()
    rendered["bounds.tsv"] = bounds_tsv(model)
    if args.command == "generate":
        if args.native_capture is None or args.identity is None:
            parser.error("generate requires an external native capture and identity")
        identity = json.loads(args.identity.read_bytes())
        oracle_manifest.check_identity(identity["reference"])
        raw = args.native_capture.read_bytes()
        verify_native(model, raw)
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        for name, data in rendered.items():
            (DIRECTORY / name).write_bytes(data)
        (DIRECTORY / "native.jsonl").write_bytes(raw)
        (DIRECTORY / "manifest.json").write_bytes(oracle_manifest.seal(
            DIRECTORY, {**metadata(), "reference": identity["reference"]}, capture=sql))
    manifest = json.loads((DIRECTORY / "manifest.json").read_bytes())
    manifest_cases.check(DIRECTORY / "manifest.json", manifest_sets()[DIRECTORY])
    verify_native(model, (DIRECTORY / "native.jsonl").read_bytes())
    oracle_manifest.check(DIRECTORY, manifest, rendered=rendered, fields=metadata(), capture=sql)

    print(f"{len(model)} independent mathematical thresholds and native observations: PASS")


if __name__ == "__main__":
    main()
