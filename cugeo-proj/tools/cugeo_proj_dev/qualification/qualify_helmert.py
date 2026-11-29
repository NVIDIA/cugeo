#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify every public native Helmert path against an independent PROJ oracle.

The default run covers all four registered direct operations in both
directions, both epoch policies of the two dynamic operations, and both
directions of the typed Qatar Grid/UTM 39N frame graph.  It exercises the
installed public Python classes; it never calls a CUDA launch symbol directly.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from ..corpus.helmert_workloads import (
    FRAME_PIPELINE,
    FRAME_INVERSE_BOUNDARY_ANCHORS,
    PROFILES,
    SEED,
    TOLERANCE_METRES,
    direct_variants,
    frame_geographic_seeds,
    geographic_corpus,
    geographic_failure_corpus,
    maximum_cartesian_errors,
    maximum_geographic_errors,
)
from ..paths import ROOT, prepare_output
from .helmert_environment import (
    _embedded_runtime_identity,
    _environment_identity,
    _git,
    _runtime,
    _sha256,
)
from .identity import (
    HELMERT_GENERATOR,
    QualificationError,
    loaded_library_identity,
    release_source_paths,
    source_bundle_identity,
)

DIRECT_IMPLEMENTATIONS = ("native-fp64",)
QUALIFICATION_SCHEMA = ROOT / "schemas/helmert-qualification.schema.json"


def _validate_record(record: dict[str, Any]) -> None:
    try:
        import jsonschema

        schema = json.loads(QUALIFICATION_SCHEMA.read_text())
        jsonschema.Draft202012Validator(schema).validate(record)
    except Exception as error:
        raise QualificationError(
            f"qualification record schema validation failed: {error}"
        ) from error


def _oracle_values(
    np: Any,
    pyproj: Any,
    pipeline: str,
    direction: str,
    longitude: Any,
    latitude: Any,
    height: Any,
    epoch: Any | None,
) -> tuple[Any, Any, Any, Any | None]:
    oracle = pyproj.Transformer.from_pipeline(pipeline)
    kwargs: dict[str, Any] = {}
    if direction == "inverse":
        kwargs["direction"] = pyproj.enums.TransformDirection.INVERSE
    if epoch is not None:
        kwargs["tt"] = epoch
    values = oracle.transform(longitude, latitude, height, **kwargs)
    return (
        np.asarray(values[0], dtype=np.float64),
        np.asarray(values[1], dtype=np.float64),
        np.asarray(values[2], dtype=np.float64),
        np.asarray(values[3], dtype=np.float64) if epoch is not None else None,
    )


def _make_transformer(cugeo_proj: Any, profile: Any, mode: str, direction: str) -> Any:
    kwargs: dict[str, Any] = {"direction": direction}
    if mode == "fixed":
        kwargs["coordinate_epoch"] = 2025.0
    elif mode == "per-row":
        kwargs["per_row_epoch"] = True
    return cugeo_proj.HelmertTransformer.from_crs(
        profile.source_epsg, profile.target_epsg, **kwargs
    )


def _copy_qualification_inputs(
    np: Any,
    cp: Any,
    stream: Any,
    coordinates: tuple[Any, Any, Any],
    *,
    epoch: Any | None = None,
    validity: Any | None = None,
    strided: bool = False,
) -> tuple[tuple[Any, Any, Any], Any | None, Any | None]:
    """Queue every qualifier input copy on its nonblocking consumer stream."""

    def coordinate(values: Any) -> Any:
        host = np.asarray(values, dtype=np.float64)
        if not strided:
            return cp.asarray(host, dtype=cp.float64)
        # Exercise a positive-stride ABI descriptor while retaining the full
        # allocation that owns the copied storage.
        backing = np.empty(host.size * 2, dtype=np.float64)
        backing[::2] = host
        return cp.asarray(backing, dtype=cp.float64)[::2]

    with stream:
        device_coordinates = tuple(coordinate(values) for values in coordinates)
        device_epoch = coordinate(epoch) if epoch is not None else None
        device_validity = cp.asarray(validity) if validity is not None else None
    return device_coordinates, device_epoch, device_validity


def _direct_case(
    np: Any,
    cp: Any,
    pyproj: Any,
    cugeo_proj: Any,
    profile: Any,
    mode: str,
    direction: str,
    implementation: str,
    random_rows: int,
) -> dict[str, Any]:
    if implementation != "native-fp64":
        raise QualificationError(
            "Helmert qualification covers native-fp64 only; accelerator challengers use the accelerator disposition workflow"
        )
    transformer = _make_transformer(cugeo_proj, profile, mode, direction)
    results = []
    maximum_horizontal = maximum_vertical = 0.0
    total = 0
    stream = cp.cuda.Stream(non_blocking=True)
    for corpus in ("representative", "adversarial"):
        count = random_rows if corpus == "representative" else 48
        longitude, latitude, height, generated_epoch = geographic_corpus(
            np, profile, corpus, count, direction=direction
        )
        epoch = None
        if mode == "fixed":
            epoch = np.full(count, 2025.0, dtype=np.float64)
        elif mode == "per-row":
            epoch = generated_epoch

        device_coordinates, device_epoch, _ = _copy_qualification_inputs(
            np,
            cp,
            stream,
            (longitude, latitude, height),
            epoch=epoch if mode == "per-row" else None,
            strided=True,
        )
        execution = transformer.transform_device(
            *device_coordinates,
            epoch=device_epoch,
            stream=stream,
            fixed_q62=implementation == "fixed-q62",
        )
        output = execution.wait()
        execution.close()
        actual = tuple(cp.asnumpy(value) for value in output[:3])
        status = cp.asnumpy(output[-1])
        if not np.all(status == cugeo_proj.RowStatus.OK):
            raise QualificationError(
                f"{profile.id}/{mode}/{direction}/{corpus}: non-OK valid row"
            )
        expected = _oracle_values(
            np,
            pyproj,
            profile.pipeline,
            direction,
            longitude,
            latitude,
            height,
            epoch,
        )
        ellipsoid = (
            profile.target_ellipsoid
            if direction == "forward"
            else profile.source_ellipsoid
        )
        horizontal, vertical = maximum_geographic_errors(
            np,
            actual,
            expected[:3],
            semi_major_metres=ellipsoid[0],
            inverse_flattening=ellipsoid[1],
        )
        maximum_horizontal = max(maximum_horizontal, horizontal)
        maximum_vertical = max(maximum_vertical, vertical)
        if mode == "per-row":
            actual_epoch = cp.asnumpy(output[3])
            if not np.array_equal(actual_epoch, epoch):
                raise QualificationError(
                    f"{profile.id}/{direction}: per-row epochs were not preserved"
                )
        total += count
        results.append(
            {
                "corpus": corpus,
                "rows": count,
                "maximum_horizontal_error_metres": horizontal,
                "maximum_vertical_error_metres": vertical,
            }
        )

    if direction == "inverse":
        count = 48
        source_lon, source_lat, source_height, generated_epoch = geographic_corpus(
            np, profile, "adversarial", count, direction="forward"
        )
        epoch = None
        if mode == "fixed":
            epoch = np.full(count, 2025.0, dtype=np.float64)
        elif mode == "per-row":
            epoch = generated_epoch
        forward_image = _oracle_values(
            np,
            pyproj,
            profile.pipeline,
            "forward",
            source_lon,
            source_lat,
            source_height,
            epoch,
        )
        device_coordinates, device_epoch, _ = _copy_qualification_inputs(
            np,
            cp,
            stream,
            forward_image[:3],
            epoch=epoch if mode == "per-row" else None,
        )
        execution = transformer.transform_device(
            *device_coordinates,
            epoch=device_epoch,
            stream=stream,
            fixed_q62=implementation == "fixed-q62",
        )
        output = execution.wait()
        execution.close()
        status = cp.asnumpy(output[-1])
        if not np.all(status == cugeo_proj.RowStatus.OK):
            raise QualificationError(
                f"{profile.id}/{mode}/{implementation}: inverse rejected its forward image"
            )
        actual = tuple(cp.asnumpy(value) for value in output[:3])
        expected = _oracle_values(
            np,
            pyproj,
            profile.pipeline,
            "inverse",
            forward_image[0],
            forward_image[1],
            forward_image[2],
            epoch,
        )
        ellipsoid = profile.source_ellipsoid
        horizontal, vertical = maximum_geographic_errors(
            np,
            actual,
            expected[:3],
            semi_major_metres=ellipsoid[0],
            inverse_flattening=ellipsoid[1],
        )
        maximum_horizontal = max(maximum_horizontal, horizontal)
        maximum_vertical = max(maximum_vertical, vertical)
        total += count
        results.append(
            {
                "corpus": "forward-image-roundtrip-inputs",
                "rows": count,
                "maximum_horizontal_error_metres": horizontal,
                "maximum_vertical_error_metres": vertical,
            }
        )

    failures = geographic_failure_corpus(np, profile, direction, mode)
    hard, hard_epoch, validity = _copy_qualification_inputs(
        np,
        cp,
        stream,
        (failures.longitude, failures.latitude, failures.height),
        epoch=failures.epoch if mode == "per-row" else None,
        validity=np.packbits(failures.validity, bitorder="little"),
    )
    execution = transformer.transform_device(
        *hard,
        epoch=hard_epoch,
        validity=validity,
        stream=stream,
        fixed_q62=implementation == "fixed-q62",
    )
    hard_output = execution.wait()
    execution.close()
    hard_status = cp.asnumpy(hard_output[-1])
    if not np.array_equal(hard_status, failures.expected_status):
        raise QualificationError(
            f"{profile.id}/{mode}/{direction}: row statuses {hard_status.tolist()} "
            f"!= {failures.expected_status.tolist()}"
        )
    rejected = failures.expected_status != cugeo_proj.RowStatus.OK
    hard_actual = tuple(cp.asnumpy(value) for value in hard_output[:3])
    for host in hard_actual:
        if not np.all(np.isnan(host[rejected])):
            raise QualificationError(
                f"{profile.id}/{mode}/{direction}: failed rows are not NaN"
            )
    accepted = ~rejected
    hard_horizontal = hard_vertical = 0.0
    if np.any(accepted):
        oracle_epoch = None
        if mode == "fixed":
            oracle_epoch = np.full(np.count_nonzero(accepted), 2025.0)
        elif mode == "per-row":
            oracle_epoch = failures.epoch[accepted]
        hard_expected = _oracle_values(
            np,
            pyproj,
            profile.pipeline,
            direction,
            failures.longitude[accepted],
            failures.latitude[accepted],
            failures.height[accepted],
            oracle_epoch,
        )
        ellipsoid = (
            profile.target_ellipsoid
            if direction == "forward"
            else profile.source_ellipsoid
        )
        hard_horizontal, hard_vertical = maximum_geographic_errors(
            np,
            tuple(value[accepted] for value in hard_actual),
            hard_expected[:3],
            semi_major_metres=ellipsoid[0],
            inverse_flattening=ellipsoid[1],
        )
        maximum_horizontal = max(maximum_horizontal, hard_horizontal)
        maximum_vertical = max(maximum_vertical, hard_vertical)
    results.append(
        {
            "corpus": "domain-status-and-subnormal-inputs",
            "rows": len(failures.longitude),
            "maximum_horizontal_error_metres": hard_horizontal,
            "maximum_vertical_error_metres": hard_vertical,
        }
    )
    passed = (
        maximum_horizontal <= TOLERANCE_METRES and maximum_vertical <= TOLERANCE_METRES
    )
    return {
        "operation_id": f"helmert:{profile.id}",
        "profile": profile.id,
        "operation": profile.operation,
        "method": f"EPSG:{profile.method}",
        "epoch_mode": mode,
        "variant": mode,
        "direction": direction,
        "implementation": implementation,
        "cuda_artifacts": ["cuda-c-helmert-fp64-v1"],
        "argument_layout_version": 1,
        "rows": total + len(failures.longitude),
        "corpora": results,
        "row_semantics": "pass",
        "failure_categories": list(failures.categories),
        "rows_by_status": {
            str(code): int(np.count_nonzero(failures.expected_status == code))
            + (total if code == 0 else 0)
            for code in range(5)
        },
        "maximum_horizontal_error_metres": maximum_horizontal,
        "maximum_vertical_error_metres": maximum_vertical,
        "result": "pass" if passed else "fail",
    }


def _frame_case(
    np: Any, cp: Any, pyproj: Any, cugeo_proj: Any, direction: str, rows: int
) -> dict[str, Any]:
    oracle = pyproj.Transformer.from_pipeline(FRAME_PIPELINE)
    qatar_projection = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        "+step +proj=tmerc +lat_0=24.45 +lon_0=51.2166666666667 "
        "+k=0.99999 +x_0=200000 +y_0=300000 +ellps=intl"
    )
    crs = (2932, 32639) if direction == "forward" else (32639, 2932)
    transformer = cugeo_proj.FrameTransformer.from_crs(*crs)
    stream = cp.cuda.Stream(non_blocking=True)
    maximum_horizontal = maximum_vertical = 0.0
    corpus_results = []
    first_inputs = None
    total = 0
    for corpus in ("representative", "adversarial"):
        count = rows if corpus == "representative" else 48
        lon, lat, height = frame_geographic_seeds(np, corpus, count)
        source_x, source_y = qatar_projection.transform(lon, lat)
        source_z = height
        forward_expected = oracle.transform(source_x, source_y, source_z)
        if direction == "forward":
            inputs = (source_x, source_y, source_z)
            expected = forward_expected
        else:
            inputs = forward_expected
            expected = oracle.transform(
                *inputs, direction=pyproj.enums.TransformDirection.INVERSE
            )
        if first_inputs is None:
            first_inputs = inputs
        device_inputs, _, _ = _copy_qualification_inputs(np, cp, stream, inputs)
        execution = transformer.transform_device(*device_inputs, stream=stream)
        output = execution.wait()
        execution.close()
        actual = tuple(cp.asnumpy(value) for value in output[:3])
        status = cp.asnumpy(output[-1])
        if not np.all(status == cugeo_proj.RowStatus.OK):
            counts = {
                str(code): int(np.count_nonzero(status == code)) for code in range(5)
            }
            counts["0"] += total
            transformer.close()
            return {
                "operation_id": "frame:epsg-2932-to-epsg-32639-height",
                "profile": "epsg-2932-to-epsg-32639-height",
                "direction": direction,
                "implementation": "native-fp64",
                "epoch_mode": "default",
                "variant": "default",
                "artifact_id": "cuda-c-frame-composition-fp64-v1",
                "cuda_artifacts": [
                    "cuda-c-tmerc-general-fp64-v1",
                    "cuda-c-helmert-fp64-v1",
                    "cuda-c-poder-engsager6-v2",
                ],
                "argument_layout_version": 1,
                "rows": total + count,
                "corpora": corpus_results,
                "row_semantics": "fail",
                "status_mismatch_count": int(np.count_nonzero(status)),
                "failing_corpus": corpus,
                "rows_by_status": counts,
                "maximum_horizontal_error_metres": None,
                "maximum_vertical_error_metres": None,
                "result": "fail",
            }
        horizontal, vertical = maximum_cartesian_errors(np, actual, expected)
        maximum_horizontal = max(maximum_horizontal, horizontal)
        maximum_vertical = max(maximum_vertical, vertical)
        total += count
        corpus_results.append(
            {
                "corpus": corpus,
                "rows": count,
                "maximum_horizontal_error_metres": horizontal,
                "maximum_vertical_error_metres": vertical,
            }
        )

    assert first_inputs is not None
    hard_rows = [
        tuple(float(first_inputs[index][0]) for index in range(3)),
        (np.nan, np.nan, np.nan),
        (np.finfo(np.float64).max,) * 3,
        (np.finfo(np.float64).max,) * 3,
    ]
    expected_status_values = [
        cugeo_proj.RowStatus.OK,
        cugeo_proj.RowStatus.INVALID_INPUT,
        cugeo_proj.RowStatus.OUT_OF_DOMAIN,
        cugeo_proj.RowStatus.NULL_INPUT,
    ]
    hard_categories = ["ok", "nonfinite", "huge-finite", "null"]
    if direction == "inverse":
        x_bounds = (468521.62963301654, 568795.3077858874)
        y_bounds = (2715194.691324701, 2898092.8430499462)
        z_bounds = (-200030.71127295776, 199973.794545956)
        for axis, (name, bounds) in enumerate(
            zip(("x", "y", "height"), (x_bounds, y_bounds, z_bounds), strict=True)
        ):
            for endpoint, side in ((bounds[0], "min"), (bounds[1], "max")):
                anchor = list(FRAME_INVERSE_BOUNDARY_ANCHORS[f"{name}_{side}"])
                hard_rows.append(tuple(anchor))
                expected_status_values.append(cugeo_proj.RowStatus.OK)
                hard_categories.append(
                    f"exact-{name}-{'minimum' if side == 'min' else 'maximum'}"
                )
                anchor[axis] = np.nextafter(
                    endpoint, -np.inf if side == "min" else np.inf
                )
                hard_rows.append(tuple(anchor))
                expected_status_values.append(cugeo_proj.RowStatus.OUT_OF_DOMAIN)
                hard_categories.append(
                    f"nextafter-{name}-{'below' if side == 'min' else 'above'}"
                )
    hard_host = np.asarray(hard_rows, dtype=np.float64)
    hard_validity = np.ones(len(hard_rows), dtype=np.bool_)
    hard_validity[3] = False
    hard, _, device_validity = _copy_qualification_inputs(
        np,
        cp,
        stream,
        tuple(hard_host[:, index] for index in range(3)),
        validity=np.packbits(hard_validity, bitorder="little"),
    )
    execution = transformer.transform_device(
        *hard,
        validity=device_validity,
        stream=stream,
    )
    hard_output = execution.wait()
    execution.close()
    expected_status = np.asarray(expected_status_values, dtype=np.uint8)
    hard_status = cp.asnumpy(hard_output[-1])
    if not np.array_equal(hard_status, expected_status):
        raise QualificationError(f"frame/{direction}: mixed row status mismatch")
    hard_actual = tuple(cp.asnumpy(value) for value in hard_output[:3])
    rejected = expected_status != cugeo_proj.RowStatus.OK
    if any(not np.all(np.isnan(value[rejected])) for value in hard_actual):
        raise QualificationError(f"frame/{direction}: failed rows are not NaN")
    accepted = ~rejected
    hard_expected = oracle.transform(
        *(hard_host[accepted, index] for index in range(3)),
        direction=(
            pyproj.enums.TransformDirection.FORWARD
            if direction == "forward"
            else pyproj.enums.TransformDirection.INVERSE
        ),
    )
    hard_horizontal, hard_vertical = maximum_cartesian_errors(
        np,
        tuple(value[accepted] for value in hard_actual),
        hard_expected,
    )
    maximum_horizontal = max(maximum_horizontal, hard_horizontal)
    maximum_vertical = max(maximum_vertical, hard_vertical)
    corpus_results.append(
        {
            "corpus": "public-envelope-boundaries-and-row-status",
            "rows": len(hard_rows),
            "categories": hard_categories,
            "maximum_horizontal_error_metres": hard_horizontal,
            "maximum_vertical_error_metres": hard_vertical,
        }
    )
    transformer.close()
    passed = (
        maximum_horizontal <= TOLERANCE_METRES and maximum_vertical <= TOLERANCE_METRES
    )
    return {
        "operation_id": "frame:epsg-2932-to-epsg-32639-height",
        "profile": "epsg-2932-to-epsg-32639-height",
        "direction": direction,
        "implementation": "native-fp64",
        "epoch_mode": "default",
        "variant": "default",
        "artifact_id": "cuda-c-frame-composition-fp64-v1",
        "cuda_artifacts": [
            "cuda-c-tmerc-general-fp64-v1",
            "cuda-c-helmert-fp64-v1",
            "cuda-c-poder-engsager6-v2",
        ],
        "argument_layout_version": 1,
        "rows": total + len(hard_rows),
        "corpora": corpus_results,
        "maximum_horizontal_error_metres": maximum_horizontal,
        "maximum_vertical_error_metres": maximum_vertical,
        "row_semantics": "pass",
        "rows_by_status": {
            str(code): int(np.count_nonzero(expected_status == code))
            + (total if code == 0 else 0)
            for code in range(5)
        },
        "result": "pass" if passed else "fail",
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".local-evidence/cuda-helmert.json")
    parser.add_argument("--random-rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.random_rows < 1:
        _build_parser().error("--random-rows must be positive")
    # The corpus module owns the stable default seed. Reject a different value
    # until it is threaded into every case, avoiding misleading evidence.
    if args.seed != SEED:
        _build_parser().error(f"--seed must currently equal {SEED}")
    output_path = pathlib.Path(args.output)
    dirty = _git(["status", "--short", "--untracked-files=all"])
    if dirty:
        print(
            "qualification refused: source tree is dirty; build and qualify an exact committed source bundle",
            file=sys.stderr,
        )
        return 2
    try:
        np, cp, pyproj, cugeo_proj = _runtime()
        cases = [
            _direct_case(
                np,
                cp,
                pyproj,
                cugeo_proj,
                PROFILES[profile_id],
                mode,
                direction,
                implementation,
                args.random_rows,
            )
            for profile_id, mode in direct_variants()
            for direction in ("forward", "inverse")
            for implementation in DIRECT_IMPLEMENTATIONS
        ]
        cases.extend(
            _frame_case(np, cp, pyproj, cugeo_proj, direction, args.random_rows)
            for direction in ("forward", "inverse")
        )
        overall = "pass" if all(case["result"] == "pass" for case in cases) else "fail"
        source_bundle = source_bundle_identity(
            release_source_paths(HELMERT_GENERATOR)
        )
        library = loaded_library_identity(cugeo_proj)
        embedded = _embedded_runtime_identity(cugeo_proj)
        registry_sha256 = _sha256(ROOT / "registry/operations.json")
        if embedded["registry_sha256"] != registry_sha256:
            raise QualificationError(
                "loaded library registry digest does not match the qualified source tree"
            )
        environment = _environment_identity(cp, pyproj, cugeo_proj)
        rows_by_status = {
            str(code): sum(case["rows_by_status"][str(code)] for case in cases)
            for code in range(5)
        }
        record = {
            "schema_version": 1,
            "case": {
                "id": "public-helmert-frame-v1",
                "generator": "tools/qualify_helmert.py",
                "seed": SEED,
                "random_rows_per_case": args.random_rows,
                "categories": [
                    "independent-proj-forward-and-inverse",
                    "ellipsoidal-horizontal-error",
                    "source-and-target-domain-endpoints",
                    "adjacent-inside-and-outside-floats",
                    "antimeridian-representations",
                    "static-fixed-and-per-row-epochs",
                    "nonfinite",
                    "huge-finite",
                    "null-precedence",
                    "mixed-status",
                    "positive-stride",
                    "nondefault-stream",
                    "native-fp64",
                ],
                "cases": cases,
            },
            "semantics": {
                "requested_crs": [
                    f"EPSG:{profile.source_epsg}<->EPSG:{profile.target_epsg}"
                    for profile in PROFILES.values()
                ]
                + ["EPSG:2932+ellipsoidal-height<->EPSG:32639+ellipsoidal-height"],
                "executed_operation": [
                    f"helmert:{profile_id}" for profile_id in PROFILES
                ]
                + ["frame:epsg-2932-to-epsg-32639-height"],
                "direct_profiles": list(PROFILES),
                "direct_directions": ["forward", "inverse"],
                "dynamic_epoch_modes": ["fixed", "per-row"],
                "frame": "EPSG:2932 promoted to 3D <-> EPSG:32639 promoted to 3D",
                "axis_policy": "always_xy",
                "direction": ["forward", "inverse"],
                "dimensions": [3, 4],
            },
            "implementation": {
                "backend": "CUDA C++ through the public cugeo-proj C/Python ABI",
                "artifact_id": "cuda-c-public-helmert-frame-suite-v1",
                "source_digest": source_bundle["sha256"],
                "argument_layout_version": {"helmert": 1, "frame": 1},
            },
            "source_identity": {
                "git_head": _git(["rev-parse", "HEAD"]),
                "git_status": _git(["status", "--short", "--untracked-files=all"]),
                "registry_sha256": registry_sha256,
                "cuda_source_sha256": embedded["cuda_source_sha256"],
                "embedded_registry_sha256": embedded["registry_sha256"],
                "generator_sha256": _sha256(pathlib.Path(__file__)),
                "source_bundle": source_bundle,
                "library": library,
            },
            "environment": environment,
            "lane": {
                "backend": "cuda",
                "device_ordinal": environment["cuda"]["device_ordinal"],
                "device_uuid": environment["cuda"]["device_uuid"],
                "compute_capability": environment["cuda"]["compute_capability"],
                "driver_version": environment["cuda"]["driver_version"],
                "runtime_version": environment["cuda"]["runtime_version"],
                "library_sha256": library["sha256"],
                "source_bundle_sha256": source_bundle["sha256"],
            },
            "numerics": {
                "storage": "float64",
                "calculation": "float64 except the explicitly selected Q1.62 sine/cosine challenger",
                "horizontal_tolerance_metres": TOLERANCE_METRES,
                "vertical_tolerance_metres": TOLERANCE_METRES,
                "geographic_metric": "vectorized pyproj.Geod.inv ellipsoidal geodesic distance configured from the output CRS semi-major axis and inverse flattening",
                "oracle": "explicit pinned PROJ pipelines; inverse uses PROJ inverse direction",
                "status_comparison_precedes_coordinate_comparison": True,
            },
            "outcomes": {
                "result": overall,
                "gpu": "executed",
                "case_count": len(cases),
                "rows": sum(case["rows"] for case in cases),
                "rows_by_status": rows_by_status,
            },
            "performance": {"measured": False},
            "provenance": {
                "implementation_source": [
                    "kernels/cuda/operations/helmert.cu",
                    "kernels/cuda/operations/frame.cu",
                ],
                "fixture_source": "deterministic runtime generation",
                "references": [
                    "artifacts/cuda/helmert_manifest.json",
                    "artifacts/cuda/frame_manifest.json",
                    "registry/operations.json",
                ],
                "qualifier_sha256": _sha256(pathlib.Path(__file__)),
                "workloads_sha256": _sha256(ROOT / "tools/helmert_workloads.py"),
                "helmert_manifest_sha256": _sha256(
                    ROOT / "artifacts/cuda/helmert_manifest.json"
                ),
                "frame_manifest_sha256": _sha256(
                    ROOT / "artifacts/cuda/frame_manifest.json"
                ),
            },
        }
        _validate_record(record)
    except QualificationError as error:
        print(f"qualification unavailable: {error}", file=sys.stderr)
        return 2
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepare_output(output_path).write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {output_path}; {len(cases)} cases; {overall}")
    return 0 if overall == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
