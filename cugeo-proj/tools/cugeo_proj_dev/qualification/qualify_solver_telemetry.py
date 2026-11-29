#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record CUDA solver paths and prove bounded-exhaustion row semantics.

Build the private diagnostic artifact first::

    CUGEO_PROJ_CUDA_ARCHS=89 cargo build --locked \
      --features qualification-telemetry --release

Then run this tool with that library. The diagnostic feature uses private
device counters and iteration caps which are compiled completely out of an
ordinary ``--features cuda`` artifact. Coordinate execution still enters via
the public Python transformer and public enqueue ABI.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import sys
from collections import Counter
from typing import Any, Sequence

import numpy as np

from ..paths import ROOT, prepare_output
from ..registry.operations import iter_2d_profiles
from .identity import (
    NATIVE_PROFILES_GENERATOR,
    release_source_paths,
    sha256_file,
    source_bundle_identity,
)
from .native_profiles.cli import _git_head, _git_status, environment_identity
from .native_profiles.evaluate import _physical_errors, _status_counts, qualify_pair
from .native_profiles.pairs import (
    ConcretePair,
    DEFAULT_RANDOM_ROWS,
    DEFAULT_REGISTRY,
    DEFAULT_SEED,
    ONE_MICROMETRE,
    STATUS_NAMES,
    _oracle_transforms,
    concrete_pairs,
    geographic_intervals,
    load_registry,
)


SCHEMA = "cugeo.proj.solver-telemetry.v1"
SCHEMA_PATH = ROOT / "schemas/solver-telemetry.schema.json"
ITERATION_BINS = 32
FORCE_GUARDED_PATH = 0xFFFFFFFE
SOLVERS = (
    "equal-earth-theta-inverse",
    "world-authalic-latitude-inverse",
    "world-authalic-polar-inverse",
    "mollweide-angle-forward",
    "eckert-iv-theta-forward",
    "eckert-vi-theta-forward",
    "natural-earth-latitude-newton",
    "natural-earth-latitude-bracketed",
    "sinusoidal-meridional-inverse",
    "robinson-newton-inverse",
    "robinson-bracketed-inverse",
    "omerc-geodetic-inverse",
    "equal-area-authalic-inverse",
    "sterea-conformal-inverse",
    "wintri-small-fast-inverse",
    "wintri-general-inverse",
    "wintri-cold-inverse",
    "wintri-antimeridian-inverse",
    "eqc-meridional-inverse",
)
SOURCE_CONFIGURERS = (
    "cylindrical",
    "equal_area",
    "sinu_robin",
    "world",
    "specialized",
    "repair",
)
DEFAULT_PROFILES = {
    "epsg-8857-equal-earth-greenwich",
    "custom-eck4-authalic-sphere",
    "custom-eck6-authalic-sphere",
    "custom-moll-authalic-sphere",
    "custom-natearth-authalic-sphere",
    "custom-sinusoidal-wgs84",
    "custom-robin-authalic-sphere",
    "custom-aea-ellipsoidal-north",
    "epsg-6933-ellipsoidal-cea",
    "custom-laea-equatorial",
    "custom-wgs84-oblique-laea",
    "epsg-6931-north-polar-laea",
    "epsg-6932-south-polar-laea",
    "custom-hotine-oblique-mercator-a-michigan",
    "custom-wgs84-oblique-stereographic",
    "custom-winkel-tripel-conventional",
    "epsg-4087-world-equidistant-cylindrical",
}


def _solver_source_bundle() -> dict[str, Any]:
    return source_bundle_identity(
        [
            *release_source_paths(NATIVE_PROFILES_GENERATOR),
            pathlib.Path(__file__).relative_to(ROOT).as_posix(),
            SCHEMA_PATH.relative_to(ROOT).as_posix(),
        ]
    )


FORCED_PROBES = (
    ("custom-moll-authalic-sphere", "forward", 3),
    ("custom-eck6-authalic-sphere", "forward", 5),
    ("custom-natearth-authalic-sphere", "inverse", 6),
    ("custom-sinusoidal-wgs84", "inverse", 8),
    ("custom-robin-authalic-sphere", "inverse", 9),
    ("custom-hotine-oblique-mercator-a-michigan", "inverse", 11),
    ("epsg-6933-ellipsoidal-cea", "inverse", 12),
    ("custom-wgs84-oblique-stereographic", "inverse", 13),
    ("custom-winkel-tripel-conventional", "inverse", 15),
    ("epsg-4087-world-equidistant-cylindrical", "inverse", 18),
)


RECORD_DTYPE = np.dtype(
    [
        ("invocations", "<u8"),
        ("successes", "<u8"),
        ("failures", "<u8"),
        ("fallbacks", "<u8"),
        ("forced_exhaustions", "<u8"),
        ("iterations", "<u8", (ITERATION_BINS,)),
    ],
    align=True,
)


class TelemetryError(RuntimeError):
    """The diagnostic artifact or a solver proof violated its contract."""


def configure_function(library: ctypes.CDLL) -> Any:
    try:
        version = library.cugeo_proj_qualification_solver_telemetry_abi_version
        configure = library.cugeo_proj_qualification_configure_solver_telemetry
    except AttributeError as error:
        raise TelemetryError(
            "library was not built with --features qualification-telemetry"
        ) from error
    version.argtypes = []
    version.restype = ctypes.c_uint32
    if version() != 1:
        raise TelemetryError("unsupported solver telemetry ABI")
    configure.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    configure.restype = ctypes.c_int
    return configure


def configure_records(
    configure: Any, records: Any, stream: Any, forced_iteration_cap: int
) -> None:
    status = configure(
        ctypes.c_void_p(int(records.data.ptr)),
        ctypes.c_uint32(len(SOLVERS)),
        ctypes.c_uint32(forced_iteration_cap),
        ctypes.c_void_p(int(stream.ptr)),
    )
    if status != 0:
        raise TelemetryError(f"CUDA telemetry configuration failed: {status}")


def serialize_records(host: np.ndarray) -> list[dict[str, Any]]:
    result = []
    for solver, row in zip(SOLVERS, host, strict=True):
        invocations = int(row["invocations"])
        histogram = {
            str(index): int(value)
            for index, value in enumerate(row["iterations"])
            if value
        }
        if sum(histogram.values()) != invocations:
            raise TelemetryError(f"{solver}: iteration histogram is incomplete")
        successes = int(row["successes"])
        failures = int(row["failures"])
        if successes + failures != invocations:
            raise TelemetryError(f"{solver}: terminal counters are incomplete")
        fallbacks = int(row["fallbacks"])
        result.append(
            {
                "solver": solver,
                "invocations": invocations,
                "successes": successes,
                "failures": failures,
                "fallbacks": fallbacks,
                "fallback_fraction": (fallbacks / invocations if invocations else None),
                "forced_exhaustions": int(row["forced_exhaustions"]),
                "iterations": histogram,
            }
        )
    return result


def all_quiet_nans(values: np.ndarray) -> bool:
    bits = np.asarray(values, dtype=np.float64).view(np.uint64)
    exponent = np.uint64(0x7FF0000000000000)
    quiet_bit = np.uint64(0x0008000000000000)
    return bool(np.all((bits & exponent) == exponent) and np.all(bits & quiet_bit))


def selected_pairs(registry: dict[str, Any]) -> list[ConcretePair]:
    pairs = []
    for family, profile in iter_2d_profiles(registry, DEFAULT_PROFILES):
        for direction in profile.get("directions", []):
            pairs.extend(concrete_pairs(family, profile, direction))
    found = {pair.profile_id for pair in pairs}
    missing = DEFAULT_PROFILES - found
    if missing:
        raise TelemetryError(f"missing telemetry profiles: {sorted(missing)}")
    return pairs


def safe_geographic_point(pair: ConcretePair) -> tuple[float, float]:
    longitudes, latitude = geographic_intervals(pair)
    interval = max(longitudes, key=lambda value: value[1] - value[0])
    return (
        interval[0] + 0.43 * (interval[1] - interval[0]),
        latitude[0] + 0.47 * (latitude[1] - latitude[0]),
    )


def public_forced_probe(
    profile_id: str,
    direction: str,
    solver_index: int,
    cap: int,
    registry: dict[str, Any],
    configure: Any,
    records: Any,
    cugeo_proj: Any,
    pyproj: Any,
    cp: Any,
    stream: Any,
) -> dict[str, Any]:
    candidates = [
        pair
        for family, profile in iter_2d_profiles(registry, {profile_id})
        for pair in concrete_pairs(family, profile, direction)
    ]
    if not candidates:
        raise TelemetryError(f"{profile_id}: no {direction} pair")
    pair = candidates[0]
    lon, lat = safe_geographic_point(pair)
    if direction == "forward":
        input_x, input_y = lon, lat
    else:
        _, oracle_forward, _ = _oracle_transforms(pair, pyproj)
        projected_x, projected_y = oracle_forward.transform(lon, lat, errcheck=True)
        input_x, input_y = float(projected_x), float(projected_y)

    records.view(cp.uint8).fill(0)
    configure_records(configure, records, stream, cap)
    # More than one warp also avoids the repair kernel's one-warp specialized
    # path, so the forced proof exercises the same generic row solver used by
    # the canonical hard-case qualification corpus.
    count = 64
    transformer = cugeo_proj.Transformer.from_crs(pair.source, pair.target)
    try:
        with stream:
            device_x = cp.full(count, input_x, dtype=cp.float64)
            device_y = cp.full(count, input_y, dtype=cp.float64)
            execution = transformer.enqueue_device(device_x, device_y, stream=stream)
        try:
            output_x, output_y, status = execution.wait()
            host_x = cp.asnumpy(output_x)
            host_y = cp.asnumpy(output_y)
            host_status = cp.asnumpy(status).astype(np.uint8, copy=False)
        finally:
            execution.close()
    finally:
        transformer.close()
    stream.synchronize()
    host_records = cp.asnumpy(records)
    selected = host_records[solver_index]
    status_counts = Counter(
        STATUS_NAMES.get(int(value), str(int(value))) for value in host_status
    )
    passed = (
        status_counts == {"NUMERICAL_FAILURE": count}
        and all_quiet_nans(host_x)
        and all_quiet_nans(host_y)
        and int(selected["forced_exhaustions"]) == count
    )
    return {
        "profile_id": profile_id,
        "direction": direction,
        "solver": SOLVERS[solver_index],
        "forced_iteration_cap": cap,
        "rows": count,
        "status_counts": dict(sorted(status_counts.items())),
        "all_output_ordinates_quiet_nan": bool(
            all_quiet_nans(host_x) and all_quiet_nans(host_y)
        ),
        "forced_exhaustions": int(selected["forced_exhaustions"]),
        "result": "pass" if passed else "fail",
    }


def public_guarded_path_probe(
    profile_id: str,
    longitude: float,
    latitude: float,
    required_solver_invocations: dict[int, int],
    registry: dict[str, Any],
    configure: Any,
    records: Any,
    cugeo_proj: Any,
    pyproj: Any,
    cp: Any,
    stream: Any,
    *,
    force_guarded_path: bool,
) -> dict[str, Any]:
    candidates = [
        pair
        for family, profile in iter_2d_profiles(registry, {profile_id})
        for pair in concrete_pairs(family, profile, "inverse")
    ]
    if not candidates:
        raise TelemetryError(f"{profile_id}: no inverse pair")
    pair = candidates[0]
    oracle, oracle_forward, _ = _oracle_transforms(pair, pyproj)
    count = 64
    expected_x = np.full(count, longitude, dtype=np.float64)
    expected_y = np.full(count, latitude, dtype=np.float64)
    projected_x, projected_y = oracle_forward.transform(
        expected_x, expected_y, errcheck=True
    )
    projected_x = np.asarray(projected_x, dtype=np.float64)
    projected_y = np.asarray(projected_y, dtype=np.float64)

    records.view(cp.uint8).fill(0)
    configure_records(
        configure,
        records,
        stream,
        FORCE_GUARDED_PATH if force_guarded_path else 0xFFFFFFFF,
    )
    transformer = cugeo_proj.Transformer.from_crs(pair.source, pair.target)
    try:
        with stream:
            device_x = cp.asarray(projected_x)
            device_y = cp.asarray(projected_y)
            validity = cp.ones(count, dtype=cp.bool_)
            execution = transformer.enqueue_device(
                device_x,
                device_y,
                validity=validity,
                stream=stream,
            )
        try:
            output_x, output_y, status = execution.wait()
            actual_x = cp.asnumpy(output_x)
            actual_y = cp.asnumpy(output_y)
            actual_status = cp.asnumpy(status).astype(np.uint8, copy=False)
        finally:
            execution.close()
    finally:
        transformer.close()
    stream.synchronize()
    host_records = cp.asnumpy(records)
    errors = _physical_errors(
        "inverse", oracle, actual_x, actual_y, expected_x, expected_y
    )
    maximum_error = float(np.max(errors)) if errors.size else None
    observed = {
        SOLVERS[index]: int(host_records[index]["invocations"])
        for index in required_solver_invocations
    }
    minimums_met = all(
        int(host_records[index]["invocations"]) >= minimum
        for index, minimum in required_solver_invocations.items()
    )
    passed = (
        bool(np.all(actual_status == 0))
        and bool(np.isfinite(actual_x).all() and np.isfinite(actual_y).all())
        and maximum_error is not None
        and maximum_error <= ONE_MICROMETRE
        and minimums_met
    )
    digest = hashlib.sha256()
    digest.update(projected_x.tobytes())
    digest.update(projected_y.tobytes())
    return {
        "profile_id": profile_id,
        "direction": "inverse",
        "geographic_anchor": [longitude, latitude],
        "rows": count,
        "input_sha256": digest.hexdigest(),
        "diagnostic_guarded_path_selector": force_guarded_path,
        "required_solver_invocations": {
            SOLVERS[index]: minimum
            for index, minimum in required_solver_invocations.items()
        },
        "observed_solver_invocations": observed,
        "maximum_horizontal_error_metres": maximum_error,
        "status_counts": _status_counts(actual_status),
        "result": "pass" if passed else "fail",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=pathlib.Path)
    parser.add_argument(
        "--registry", type=pathlib.Path, default=DEFAULT_REGISTRY
    )
    parser.add_argument("--output", default="-")
    parser.add_argument("--random-rows", type=int, default=DEFAULT_RANDOM_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    library_path = args.library.resolve()
    if not library_path.is_file():
        raise TelemetryError(f"library does not exist: {library_path}")
    os.environ["CUGEO_PROJ_LIBRARY"] = str(library_path)

    try:
        import cupy as cp
        import pyproj
        import cugeo.proj as cugeo_proj
    except ImportError as error:
        raise TelemetryError(
            "run with the qualification Python environment and PYTHONPATH=."
        ) from error

    pyproj.network.set_network_enabled(active=False)
    cp.cuda.Device().use()
    stream = cp.cuda.Stream(non_blocking=True)
    library = ctypes.CDLL(str(library_path))
    configure = configure_function(library)
    records = cp.zeros(len(SOLVERS), dtype=RECORD_DTYPE)
    configure_records(configure, records, stream, 0xFFFFFFFF)

    registry = load_registry(args.registry.resolve())
    outcomes = []
    for pair in selected_pairs(registry):
        result = qualify_pair(
            pair,
            args.random_rows,
            args.seed,
            ONE_MICROMETRE,
            cugeo_proj,
            pyproj,
            cp,
            stream,
        )
        outcomes.append(
            {
                "profile_id": pair.profile_id,
                "direction": pair.direction,
                "source": pair.source,
                "target": pair.target,
                "result": result["result"],
                "rows": result["rows"],
            }
        )
    stream.synchronize()
    ordinary_records = serialize_records(cp.asnumpy(records))

    guarded = [
        public_guarded_path_probe(
            "custom-robin-authalic-sphere",
            30.0,
            30.0,
            {9: 64, 10: 64},
            registry,
            configure,
            records,
            cugeo_proj,
            pyproj,
            cp,
            stream,
            force_guarded_path=True,
        ),
        public_guarded_path_probe(
            "custom-winkel-tripel-conventional",
            -180.0,
            -62.75,
            {15: 64, 16: 64, 17: 64},
            registry,
            configure,
            records,
            cugeo_proj,
            pyproj,
            cp,
            stream,
            force_guarded_path=False,
        ),
    ]

    forced = []
    for cap in (0, 1):
        for profile_id, direction, solver_index in FORCED_PROBES:
            forced.append(
                public_forced_probe(
                    profile_id,
                    direction,
                    solver_index,
                    cap,
                    registry,
                    configure,
                    records,
                    cugeo_proj,
                    pyproj,
                    cp,
                    stream,
                )
            )

    all_outcomes_pass = all(item["result"] == "pass" for item in outcomes)
    all_guarded_pass = all(item["result"] == "pass" for item in guarded)
    all_forced_pass = all(item["result"] == "pass" for item in forced)
    document = {
        "schema": SCHEMA,
        "source_identity": {
            "git_head": _git_head(),
            "git_status": _git_status(),
            "source_bundle": _solver_source_bundle(),
            "library": {
                "path": str(library_path),
                "sha256": sha256_file(library_path),
            },
            "generator": {
                "path": pathlib.Path(__file__).relative_to(ROOT).as_posix(),
                "sha256": sha256_file(pathlib.Path(__file__)),
            },
        },
        "environment": environment_identity(cp, pyproj, cugeo_proj),
        "diagnostic_build": {
            "cargo_features": ["qualification-telemetry"],
            "telemetry_abi_version": 1,
            "iteration_bins": ITERATION_BINS,
            "configured_translation_units": list(SOURCE_CONFIGURERS),
            "production_contract": "private counters and iteration caps are absent unless CUGEO_PROJ_QUALIFICATION_TELEMETRY is defined",
        },
        "corpus": {
            "seed": args.seed,
            "random_rows_per_pair": args.random_rows,
            "profiles": sorted(DEFAULT_PROFILES),
            "pair_outcomes": outcomes,
        },
        "ordinary_execution": {
            "result": "pass" if all_outcomes_pass else "fail",
            "solvers": ordinary_records,
        },
        "guarded_path_execution": {
            "result": "pass" if all_guarded_pass else "fail",
            "probes": guarded,
        },
        "forced_exhaustion": {
            "result": "pass" if all_forced_pass else "fail",
            "public_enqueue_path": True,
            "probes": forced,
        },
        "result": (
            "pass"
            if all_outcomes_pass and all_guarded_pass and all_forced_pass
            else "fail"
        ),
    }
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.output == "-":
        sys.stdout.write(text)
    else:
        prepare_output(args.output).write_text(text)
    return 0 if document["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
