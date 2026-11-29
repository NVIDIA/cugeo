# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation of one concrete pair through the public CUDA API.

Status and validity are compared before coordinates. Coordinate errors are
physical horizontal distances in metres against the independent oracle.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable

import numpy as np

from ...oracle.world_analytic import _moll_analytic_polar_forward, _world_exact_pole
from ...percentile import percentile
from ..identity import QualificationError
from .corpus import fill_forward_oracle, forward_corpus
from .inverse_corpus import inverse_corpus
from .pairs import (
    ConcretePair,
    Corpus,
    STATUS_NAMES,
    UTM_PROFILES,
    WORLD_FAMILIES,
    _oracle_transform,
    _oracle_transforms,
    explained_inverse_bounds,
)


def _ordered_float_bits(value: float) -> int:
    bits = int(np.asarray(value, dtype=np.float64).view(np.uint64))
    sign = 1 << 63
    return (~bits & ((1 << 64) - 1)) if bits & sign else bits | sign


def ulp_distance(actual: float, expected: float) -> int:
    if not math.isfinite(actual) or not math.isfinite(expected):
        raise ValueError("ULP distance requires finite values")
    if actual == expected:
        return 0
    return abs(_ordered_float_bits(actual) - _ordered_float_bits(expected))


def _axis_scales_to_metres(crs: Any) -> tuple[float, float]:
    axis_info = crs.axis_info
    if len(axis_info) < 2:
        return 1.0, 1.0
    scales = []
    for axis in axis_info[:2]:
        value = getattr(axis, "unit_conversion_factor", None)
        scales.append(float(value) if value and math.isfinite(value) else 1.0)
    return scales[0], scales[1]


def _physical_errors(
    direction: str,
    oracle: Any,
    actual_x: np.ndarray,
    actual_y: np.ndarray,
    expected_x: np.ndarray,
    expected_y: np.ndarray,
) -> np.ndarray:
    if direction == "forward":
        x_scale, y_scale = _axis_scales_to_metres(oracle.target_crs)
        return np.hypot(
            (actual_x - expected_x) * x_scale,
            (actual_y - expected_y) * y_scale,
        )
    geod = oracle.target_crs.get_geod()
    _, _, distance = geod.inv(expected_x, expected_y, actual_x, actual_y)
    result = np.abs(np.asarray(distance, dtype=np.float64))
    # Some PROJ geodesics return NaN when both positions are on a pole, where
    # longitude is undefined. A local angular metric is stable there and for
    # the sub-micrometre differences this qualifier accepts.
    pole = (
        ~np.isfinite(result)
        & np.isclose(np.abs(expected_y), 90.0, rtol=0.0, atol=1e-12)
        & np.isclose(np.abs(actual_y), 90.0, rtol=0.0, atol=1e-12)
    )
    if np.any(pole):
        expected_latitude = np.deg2rad(expected_y[pole])
        latitude_delta = np.deg2rad(actual_y[pole] - expected_y[pole])
        longitude_delta = (np.deg2rad(actual_x[pole] - expected_x[pole]) + math.pi) % (
            2.0 * math.pi
        ) - math.pi
        radius = float(getattr(geod, "a", 6_378_137.0))
        result[pole] = radius * np.hypot(
            latitude_delta,
            longitude_delta * np.cos(expected_latitude),
        )
    return result


def _world_inverse_residual_errors(
    pair: ConcretePair,
    corpus: Corpus,
    oracle_forward: Any,
    rows: np.ndarray,
    actual_longitude: np.ndarray,
    actual_latitude: np.ndarray,
) -> np.ndarray:
    """Measure an inverse by independently forwarding its returned position."""
    projected_x, projected_y = _oracle_transform(
        oracle_forward, actual_longitude, actual_latitude
    )
    for offset, (longitude, latitude) in enumerate(
        zip(actual_longitude, actual_latitude, strict=True)
    ):
        if pair.family == "moll" and abs(float(latitude)) >= 89.0:
            projected_x[offset], projected_y[offset] = _moll_analytic_polar_forward(
                pair, oracle_forward, float(longitude), float(latitude)
            )
        elif abs(float(latitude)) == 90.0:
            projected_x[offset], projected_y[offset] = _world_exact_pole(
                pair, oracle_forward, float(longitude), float(latitude)
            )
    x_scale, y_scale = _axis_scales_to_metres(oracle_forward.target_crs)
    input_x = np.asarray(corpus.x, dtype=np.float64)[rows]
    input_y = np.asarray(corpus.y, dtype=np.float64)[rows]
    result = np.hypot(
        (projected_x - input_x) * x_scale,
        (projected_y - input_y) * y_scale,
    )
    # A shifted central meridian maps both sides of the antimeridian cut to
    # the same represented longitude. For the independently constructed
    # analytic outline anchor, compare that returned geographic position
    # directly; a forward transform cannot recover which side of the cut the
    # projected point occupied.
    outline = np.asarray(
        [corpus.category[int(row)] == "inverse-outline-boundary" for row in rows]
    )
    if np.any(outline):
        expected_longitude = np.asarray(corpus.expected_x, dtype=np.float64)[rows][
            outline
        ]
        expected_latitude = np.asarray(corpus.expected_y, dtype=np.float64)[rows][
            outline
        ]
        geod = oracle_forward.source_crs.get_geod()
        _, _, distance = geod.inv(
            expected_longitude,
            expected_latitude,
            actual_longitude[outline],
            actual_latitude[outline],
        )
        result[outline] = np.abs(np.asarray(distance, dtype=np.float64))
    return result


def _json_number(value: float) -> float | str:
    if math.isnan(value):
        return "NaN"
    if value == math.inf:
        return "+Infinity"
    if value == -math.inf:
        return "-Infinity"
    return float(value)


def _row_details(
    corpus: Corpus,
    index: int,
    actual_x: np.ndarray,
    actual_y: np.ndarray,
) -> dict[str, Any]:
    return {
        "input": [_json_number(corpus.x[index]), _json_number(corpus.y[index])],
        "expected_output": [
            _json_number(corpus.expected_x[index]),
            _json_number(corpus.expected_y[index]),
        ],
        "actual_output": [
            _json_number(float(actual_x[index])),
            _json_number(float(actual_y[index])),
        ],
    }


def _status_counts(values: Iterable[int]) -> dict[str, int]:
    counts = Counter(
        STATUS_NAMES.get(int(value), f"UNKNOWN_{int(value)}") for value in values
    )
    return dict(sorted(counts.items()))


def reference_success_refusals(corpus: Corpus, oracle: Any, actual_status: Any) -> Any:
    reference_x, reference_y = oracle.transform(corpus.x, corpus.y, errcheck=False)
    evaluable = (np.asarray(corpus.valid, dtype=bool)
                 & np.isfinite(corpus.x) & np.isfinite(corpus.y)
                 & np.isfinite(reference_x) & np.isfinite(reference_y))
    return np.flatnonzero(evaluable & (np.asarray(actual_status) != 0))


def validate_reference_runtime(plan_identity: dict[str, Any], oracle_version: str) -> None:
    runtime = plan_identity.get("proj_version")
    if not runtime or not oracle_version or runtime != oracle_version:
        raise QualificationError(
            f"selected runtime PROJ {runtime!r} differs from oracle PROJ {oracle_version!r}"
        )


def evaluate_corpus(
    pair: ConcretePair,
    corpus: Corpus,
    transformer: Any,
    oracle: Any,
    oracle_forward: Any,
    cp: Any,
    stream: Any,
    tolerance_metres: float,
) -> dict[str, Any]:
    with stream:
        device_x = cp.asarray(corpus.x, dtype=cp.float64)
        device_y = cp.asarray(corpus.y, dtype=cp.float64)
        device_validity = cp.asarray(corpus.valid, dtype=cp.bool_)
        execution = transformer.enqueue_device(
            device_x, device_y, validity=device_validity, stream=stream
        )
    try:
        output_x, output_y, device_status = execution.wait()
        actual_x = cp.asnumpy(output_x)
        actual_y = cp.asnumpy(output_y)
        actual_status = cp.asnumpy(device_status).astype(np.uint8, copy=False)
    finally:
        execution.close()

    expected_status = np.asarray(corpus.expected_status, dtype=np.uint8)
    reference_refusals = reference_success_refusals(corpus, oracle, actual_status)
    status_mismatch = np.flatnonzero(actual_status != expected_status)
    failure_output = np.flatnonzero(
        (actual_status != 0) & ~(np.isnan(actual_x) & np.isnan(actual_y))
    )
    comparison = np.flatnonzero((expected_status == 0) & (actual_status == 0))
    expected_x = np.asarray(corpus.expected_x, dtype=np.float64)[comparison]
    expected_y = np.asarray(corpus.expected_y, dtype=np.float64)[comparison]
    finite_output = np.isfinite(actual_x[comparison]) & np.isfinite(
        actual_y[comparison]
    )

    errors: list[dict[str, Any]] = [
        {"kind": "reference-success-refused", "row": int(index),
         "category": corpus.category[index], "actual": STATUS_NAMES.get(int(actual_status[index]), "UNKNOWN")}
        for index in reference_refusals[:20]
    ]
    for index in status_mismatch[:20]:
        errors.append(
            {
                "kind": "status-mismatch",
                "row": int(index),
                "category": corpus.category[index],
                "expected": STATUS_NAMES[int(expected_status[index])],
                "actual": STATUS_NAMES.get(
                    int(actual_status[index]), str(actual_status[index])
                ),
                **_row_details(corpus, int(index), actual_x, actual_y),
            }
        )
    for index in failure_output[: max(0, 20 - len(errors))]:
        errors.append(
            {
                "kind": "failed-row-output-not-nan",
                "row": int(index),
                "category": corpus.category[index],
                **_row_details(corpus, int(index), actual_x, actual_y),
            }
        )

    physical_values: list[float] = []
    ulp_values: list[int] = []
    undefined_longitude_ulp_rows = 0
    if comparison.size:
        finite_indices = comparison[finite_output]
        inverse_coordinate_error = None
        inverse_residual_error = None
        if pair.direction == "inverse" and pair.family in WORLD_FAMILIES:
            inverse_residual_error = _world_inverse_residual_errors(
                pair,
                corpus,
                oracle_forward,
                finite_indices,
                actual_x[finite_indices],
                actual_y[finite_indices],
            )
            if pair.family == "moll":
                inverse_coordinate_error = np.asarray(
                    _physical_errors(
                        pair.direction,
                        oracle,
                        actual_x[finite_indices],
                        actual_y[finite_indices],
                        expected_x[finite_output],
                        expected_y[finite_output],
                    ),
                    dtype=np.float64,
                )
                physical = np.maximum(inverse_coordinate_error, inverse_residual_error)
                error_kind = "inverse-coordinate-or-forward-residual"
            else:
                physical = inverse_residual_error
                error_kind = "inverse-forward-residual"
        else:
            physical = np.asarray(
                _physical_errors(
                    pair.direction,
                    oracle,
                    actual_x[finite_indices],
                    actual_y[finite_indices],
                    expected_x[finite_output],
                    expected_y[finite_output],
                ),
                dtype=np.float64,
            )
            error_kind = "physical-error"
        finite_physical = np.isfinite(physical)
        physical_values = [float(value) for value in physical[finite_physical]]
        for row, expected_first, expected_second in zip(
            finite_indices,
            expected_x[finite_output],
            expected_y[finite_output],
            strict=True,
        ):
            actual_first = float(actual_x[row])
            if pair.direction == "inverse":
                actual_first += 360.0 * round((expected_first - actual_first) / 360.0)
            if (
                pair.direction == "inverse"
                and corpus.category[int(row)] == "laea-inverse-analytic-polar-anchor"
                and abs(float(expected_second)) == 90.0
            ):
                undefined_longitude_ulp_rows += 1
            else:
                ulp_values.append(ulp_distance(actual_first, float(expected_first)))
            ulp_values.append(
                ulp_distance(float(actual_y[row]), float(expected_second))
            )

        nonfinite_comparisons = comparison[~finite_output]
        for index in nonfinite_comparisons[: max(0, 20 - len(errors))]:
            errors.append(
                {
                    "kind": "successful-row-output-nonfinite",
                    "row": int(index),
                    "category": corpus.category[index],
                    **_row_details(corpus, int(index), actual_x, actual_y),
                }
            )
        if physical.size:
            failing_offsets = np.flatnonzero(
                finite_physical & (physical > tolerance_metres)
            )
            for offset in failing_offsets[: max(0, 20 - len(errors))]:
                index = int(finite_indices[offset])
                errors.append(
                    {
                        "kind": error_kind,
                        "row": index,
                        "category": corpus.category[index],
                        "horizontal_error_metres": float(physical[offset]),
                        **(
                            {
                                "inverse_coordinate_error_metres": float(
                                    inverse_coordinate_error[offset]
                                ),
                                "inverse_forward_residual_metres": float(
                                    inverse_residual_error[offset]
                                ),
                            }
                            if inverse_coordinate_error is not None
                            and inverse_residual_error is not None
                            else {}
                        ),
                        **_row_details(corpus, index, actual_x, actual_y),
                    }
                )
            nonfinite_physical = finite_indices[~finite_physical]
            for index in nonfinite_physical[: max(0, 20 - len(errors))]:
                errors.append(
                    {
                        "kind": "nonfinite-physical-error",
                        "row": int(index),
                        "category": corpus.category[index],
                        **_row_details(corpus, int(index), actual_x, actual_y),
                    }
                )

    maximum = max(physical_values, default=None)
    passed = (
        not reference_refusals.size
        and not status_mismatch.size
        and not failure_output.size
        and len(physical_values) == comparison.size
        and maximum is not None
        and maximum <= tolerance_metres
    )
    return {
        "result": "pass" if passed else "fail",
        "source": pair.source,
        "target": pair.target,
        "rows": len(corpus.x),
        "comparison_rows": int(comparison.size),
        "expected_rows_by_status": _status_counts(expected_status),
        "actual_rows_by_status": _status_counts(actual_status),
        "status_mismatch_count": int(status_mismatch.size),
        "reference_success_refused_count": int(reference_refusals.size),
        "failed_row_non_nan_count": int(failure_output.size),
        "maximum_horizontal_error_metres": maximum,
        "p95_horizontal_error_metres": percentile(physical_values, 0.95),
        "maximum_ordinate_ulp_error": max(ulp_values, default=None),
        "undefined_longitude_ulp_rows": undefined_longitude_ulp_rows,
        "comparison_metric": (
            "maximum of target-geographic error and independent forward-projection residual in metres"
            if pair.direction == "inverse" and pair.family == "moll"
            else "inverse forward-projection residual in metres"
            if pair.direction == "inverse" and pair.family in WORLD_FAMILIES
            else "physical horizontal error in metres"
        ),
        "oracle_findings": corpus.oracle_findings,
        "errors": errors,
        "_physical_errors_metres": physical_values,
    }


def _expected_native_support(profile: dict[str, Any]) -> bool:
    if profile.get("scope") != "supported":
        return False
    return profile.get("status") in {"implemented", "qualified"}


def qualify_pair(
    pair: ConcretePair,
    random_rows: int,
    seed: int,
    tolerance_metres: float,
    cugeo_proj: Any,
    pyproj: Any,
    cp: Any,
    stream: Any,
) -> dict[str, Any]:
    try:
        oracle, oracle_forward, oracle_inverse = _oracle_transforms(pair, pyproj)
    except Exception as error:
        return {
            "result": "oracle-unavailable",
            "source": pair.source,
            "target": pair.target,
            "rows": 0,
            "comparison_rows": 0,
            "errors": [{"kind": "oracle-unavailable", "message": str(error)}],
        }

    try:
        # Strings deliberately select the public CRS-string planning API even
        # when both identifiers happen to be EPSG authorities.
        transformer = cugeo_proj.Transformer.from_crs(str(pair.source), str(pair.target))
    except cugeo_proj.UnsupportedError as error:
        return {
            "result": "unsupported",
            "source": pair.source,
            "target": pair.target,
            "rows": 0,
            "comparison_rows": 0,
            "errors": [{"kind": "cugeo-proj-unsupported", "message": str(error)}],
            "oracle": {
                "description": oracle.description,
                "definition": oracle.definition,
            },
        }
    except Exception as error:
        if not _expected_native_support(pair.profile):
            return {
                "result": "unsupported",
                "source": pair.source,
                "target": pair.target,
                "rows": 0,
                "comparison_rows": 0,
                "errors": [
                    {
                        "kind": "expected-plan-rejection",
                        "message": str(error),
                    }
                ],
            }
        return {
            "result": "fail",
            "source": pair.source,
            "target": pair.target,
            "rows": 0,
            "comparison_rows": 0,
            "errors": [{"kind": "plan-error", "message": str(error)}],
        }

    try:
        plan_identity = transformer.explain()
        validate_reference_runtime(plan_identity, pyproj.proj_version_str)
        if pair.direction == "forward":
            corpus, _ = forward_corpus(pair, random_rows, seed)
            fill_forward_oracle(corpus, oracle_forward, pair)
        else:
            corpus = inverse_corpus(
                pair,
                oracle_forward,
                oracle_inverse,
                random_rows,
                seed,
                explained_inverse_bounds(plan_identity),
            )
        if pair.profile_id in UTM_PROFILES:
            reference_x, reference_y = oracle.transform(corpus.x, corpus.y, errcheck=False)
            for i, valid in enumerate(corpus.valid):
                if valid and np.isfinite(corpus.x[i]) and np.isfinite(corpus.y[i]) and np.isfinite(reference_x[i]) and np.isfinite(reference_y[i]):
                    corpus.expected_status[i] = 0
                    corpus.expected_x[i], corpus.expected_y[i] = reference_x[i], reference_y[i]
        result = evaluate_corpus(
            pair,
            corpus,
            transformer,
            oracle,
            oracle_forward,
            cp,
            stream,
            tolerance_metres,
        )
        result["plan_identity"] = plan_identity
        result["prepared_identity"] = transformer.prepared_explain()
        result["oracle"] = {
            "description": oracle.description,
            "definition": oracle.definition,
        }
        return result
    except Exception as error:
        return {
            "result": "fail",
            "source": pair.source,
            "target": pair.target,
            "rows": 0,
            "comparison_rows": 0,
            "errors": [{"kind": "execution-error", "message": str(error)}],
        }
    finally:
        transformer.close()


def _aggregate_direction(
    profile: dict[str, Any], pair_results: list[dict[str, Any]]
) -> dict[str, Any]:
    results = Counter(item["result"] for item in pair_results)
    expected_support = _expected_native_support(profile)
    failing = results["fail"] or (expected_support and results["oracle-unavailable"])
    unexpected_unsupported = expected_support and results["unsupported"]
    if failing or unexpected_unsupported:
        result = "fail"
    elif results["pass"] == len(pair_results):
        result = "pass"
    elif results["unsupported"] == len(pair_results):
        result = "unsupported"
    elif results["oracle-unavailable"] == len(pair_results):
        result = "oracle-unavailable"
    else:
        result = "partial"

    status_expected: Counter[str] = Counter()
    status_actual: Counter[str] = Counter()
    errors = []
    oracle_findings = []
    maximum_values = []
    physical_values = []
    ulp_values = []
    for item in pair_results:
        status_expected.update(item.get("expected_rows_by_status", {}))
        status_actual.update(item.get("actual_rows_by_status", {}))
        maximum = item.get("maximum_horizontal_error_metres")
        if maximum is not None:
            maximum_values.append(float(maximum))
        physical_values.extend(item.pop("_physical_errors_metres", []))
        ulp = item.get("maximum_ordinate_ulp_error")
        if ulp is not None:
            ulp_values.append(int(ulp))
        for error in item.get("errors", []):
            if len(errors) < 40:
                errors.append(
                    {
                        "source": item["source"],
                        "target": item["target"],
                        **error,
                    }
                )
        for finding in item.get("oracle_findings", []):
            oracle_findings.append(
                {
                    "source": item["source"],
                    "target": item["target"],
                    **finding,
                }
            )
    return {
        "result": result,
        "expected_native_support": expected_support,
        "concrete_pairs": len(pair_results),
        "pair_results_by_outcome": dict(sorted(results.items())),
        "rows": sum(int(item.get("rows", 0)) for item in pair_results),
        "comparison_rows": sum(
            int(item.get("comparison_rows", 0)) for item in pair_results
        ),
        "expected_rows_by_status": dict(sorted(status_expected.items())),
        "actual_rows_by_status": dict(sorted(status_actual.items())),
        "status_mismatch_count": sum(
            int(item.get("status_mismatch_count", 0)) for item in pair_results
        ),
        "failed_row_non_nan_count": sum(
            int(item.get("failed_row_non_nan_count", 0)) for item in pair_results
        ),
        "maximum_horizontal_error_metres": max(maximum_values, default=None),
        "p95_horizontal_error_metres": percentile(physical_values, 0.95),
        "maximum_ordinate_ulp_error": max(ulp_values, default=None),
        "oracle_finding_count": len(oracle_findings),
        "oracle_findings": oracle_findings,
        "errors": errors,
        "pairs": pair_results,
    }
