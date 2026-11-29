# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate coordinate acceptance independently of implementation coverage."""

import json
import math

from ..paths import ROOT

CONTRACT = {
    "computational_domain_authority": "selected-runtime-proj-algorithm",
    "normalization_and_boundary_tolerance": "selected-runtime-proj-algorithm",
    "area_of_use": "metadata-only",
    "validation_coverage": "evidence-only",
    "maximum_horizontal_error_metres": 1e-6,
    "failure_semantics": {
        "nonfinite_input": "INVALID_INPUT",
        "computational_domain": "OUT_OF_DOMAIN",
        "numerical_inability": "NUMERICAL_FAILURE",
    },
    "execution_selection": "explicit-no-fallback-or-zone-switch",
}
# Generated from compiled Serde definitions; a Rust test checks structural parity.
FIELD_SCHEMA = json.loads((ROOT / "registry/contract-fields.json").read_text())
LIMIT_FIELDS = set(FIELD_SCHEMA["ProjectionLimits"])
PROFILE_FIELDS = set(FIELD_SCHEMA["Profile"])
GEOGRAPHIC_FIELDS = set(FIELD_SCHEMA["GeographicLimits"])


def _finite(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _bounds(value):
    return isinstance(value, list) and len(value) == 2 and all(_finite(v) for v in value) and value[0] <= value[1]


def _intervals(value):
    return isinstance(value, list) and bool(value) and all(_bounds(v) for v in value)


def _longitude(value):
    return _bounds(value) or (_keys(value, FIELD_SCHEMA["LongitudeUnion"]) and _intervals(value["union"]))


def _geographic(value):
    if not _keys(value, ("longitude_representation_degrees",), GEOGRAPHIC_FIELDS):
        return False
    return _bounds(value["longitude_representation_degrees"]) and all(v is None or _bounds(v) for v in value.values())


def _area(value):
    return (_keys(value, FIELD_SCHEMA["AreaOfUse"]) and _longitude(value["longitude_degrees"])
            and _bounds(value["latitude_degrees"]))


def _user_coordinate_convention(value):
    return (_keys(value, FIELD_SCHEMA["UserCoordinateConvention"])
            and all(isinstance(item, bool) if key == "datum_equivalence_claimed" else isinstance(item, str)
                    for key, item in value.items()))


def _projection_limits(value):
    if not _keys(value, (), LIMIT_FIELDS) or not any(v is not None for v in value.values()):
        return False
    bounds = {"easting_metres", "latitude_degrees", "latitude_recovery_degrees",
              "longitude_representation_degrees", "northing_metres", "x_native_units", "y_native_units"}
    scalars = {"centre_max_normalized_rho", "central_meridian_degrees", "maximum_normalized_rho",
               "minimum_cos_c", "minimum_cos_latitude_squared", "unit_to_metre", "unit_vector_discriminant_minimum"}
    for key, item in value.items():
        if item is None:
            continue
        if key in bounds:
            if not _bounds(item): return False
        elif key in scalars:
            if not _finite(item) or (key == "unit_to_metre" and item <= 0): return False
        elif key == "longitude_degrees":
            if not _longitude(item): return False
        elif not isinstance(item, str):
            return False
    return True


COORDINATE_BOUND_TYPES = {
    "helmert": "HelmertImplementationBounds",
    "geocentric-conversion": "GeocentricImplementationBounds",
    "frame-composition": "FrameImplementationBounds",
}
COORDINATE_OPTIONAL_FIELDS = {
    "HelmertImplementationBounds": {"maximum_absolute_epoch_delta_years"},
    "GeocentricImplementationBounds": {"inverse_input"},
    "GeographicInputBounds": {"epoch_decimal_years"},
    "GeocentricProjectedBounds": {"x_metres", "y_metres", "recovered_longitude_degrees", "recovered_latitude_degrees"},
}


def without_absent_options(value, optional):
    """Omit nulls only for declared optional keys; preserve all other values."""
    if not isinstance(value, dict):
        return value
    return {key: item for key, item in value.items() if key not in optional or item is not None}


def _coordinate_input_kind(family, direction, value):
    if family == "helmert": return "GeographicInputBounds"
    if family == "frame-composition": return "ProjectedInputBounds"
    if direction == "inverse_input": return "GeocentricInputBounds"
    return "GeographicInputBounds" if isinstance(value, dict) and "longitude_degrees" in value else "GeocentricProjectedBounds"


def coordinate_bounds_values(value, family):
    result = without_absent_options(value, COORDINATE_OPTIONAL_FIELDS.get(COORDINATE_BOUND_TYPES[family], ()))
    if isinstance(result, dict):
        for direction in ("forward_input", "inverse_input"):
            if direction in result:
                kind = _coordinate_input_kind(family, direction, result[direction])
                result[direction] = without_absent_options(result[direction], COORDINATE_OPTIONAL_FIELDS.get(kind, ()))
    return result


def _coordinate_input(value, kind):
    optional = COORDINATE_OPTIONAL_FIELDS.get(kind, set())
    required = set(FIELD_SCHEMA[kind]) - optional
    if not _keys(value, required, FIELD_SCHEMA[kind]):
        return False
    for key, item in value.items():
        if item is None and key in optional: continue
        if key in ("longitude_degrees", "recovered_longitude_degrees"):
            if not _intervals(item): return False
        elif not _bounds(item): return False
    return True


def _coordinate_limits(value, family):
    if not _keys(value, FIELD_SCHEMA["CoordinateImplementationLimits"]) or value["reference_equivalence"] != "not-established":
        return False
    kind = COORDINATE_BOUND_TYPES.get(family)
    if kind is None: return False
    bounds = value["bounds"]
    optional = COORDINATE_OPTIONAL_FIELDS.get(kind, set())
    if not _keys(bounds, set(FIELD_SCHEMA[kind]) - optional, FIELD_SCHEMA[kind]) or bounds["endpoints"] != "inclusive": return False
    for direction in ("forward_input", "inverse_input"):
        item = bounds.get(direction)
        if item is None and family == "geocentric-conversion" and direction == "inverse_input": continue
        input_kind = _coordinate_input_kind(family, direction, item)
        if not _coordinate_input(item, input_kind): return False
    if family == "helmert":
        delta = bounds.get("maximum_absolute_epoch_delta_years")
        if delta is not None and (not _finite(delta) or delta < 0): return False
    if family == "frame-composition" and any(not isinstance(bounds[k], bool) for k in ("inverse_input_is_forward_image_envelope", "rectangle_membership_guaranteed")): return False
    return True


def _keys(value, required, optional=()):
    return isinstance(value, dict) and set(required) <= value.keys() <= set(required) | set(optional)


def validate_coordinate_contract(registry):
    errors = []
    if not _keys(registry, FIELD_SCHEMA["Registry"]):
        errors.append("missing or unknown registry contract fields")
    contract = registry.get("coordinate_contract")
    if contract != CONTRACT or not _keys(contract, CONTRACT):
        errors.append("missing, unknown or contradictory coordinate_contract semantics")
    for operation in registry.get("operations", []):
        for profile in operation.get("profiles", []):
            context = str(profile.get("id", "<missing>"))
            if not _keys(profile, ("implementation_limits", "numerical_budget"), PROFILE_FIELDS):
                errors.append(f"{context}: missing or unknown profile contract fields")
            convention = profile.get("user_coordinate_convention")
            if convention is not None and not _user_coordinate_convention(convention):
                errors.append(f"{context}: invalid user_coordinate_convention metadata")
            limits = profile.get("implementation_limits")
            if (limits is None) != (profile.get("id") == FIELD_SCHEMA["reference_algorithm_profile"]):
                errors.append(f"{context}: implementation limit presence disagrees with execution domain")
            if any(key in profile for key in ("domains", "qualified_geographic_domain", "tolerance")):
                errors.append(f"{context}: obsolete admission/qualification contract")
            samples = profile.get("validation_sample_bounds")
            if samples is not None and not _geographic(samples):
                errors.append(f"{context}: invalid validation sample metadata")
            if limits is not None:
                directions = {"forward", "inverse"}
                if (not _keys(limits, ("reference_equivalence",), set(FIELD_SCHEMA["ImplementationLimits"]))
                        or not directions & limits.keys()):
                    errors.append(f"{context}: missing or unknown implementation_limits semantics")
                    continue
                if limits["reference_equivalence"] != "not-established":
                    errors.append(f"{context}: implementation limits cannot assert PROJ equivalence")
                geographic = limits.get("geographic")
                if geographic is not None and not _geographic(geographic):
                    errors.append(f"{context}: invalid geographic implementation limits")
                for direction in sorted(directions & limits.keys()):
                    if not _projection_limits(limits[direction]):
                        errors.append(f"{context}: unknown {direction} implementation limit")
            area = profile.get("area_of_use")
            if area is not None and not _area(area):
                errors.append(f"{context}: invalid area_of_use metadata")
            budget = profile.get("numerical_budget")
            if not _keys(budget, FIELD_SCHEMA["ProjectionNumericalBudget"]):
                errors.append(f"{context}: invalid numerical budget")
                continue
            if budget["status"] not in ("implemented-unqualified", "qualified", "unsupported"):
                errors.append(f"{context}: unknown numerical qualification status")
            target = budget["target_horizontal_metres"]
            if (isinstance(target, bool) or not isinstance(target, (int, float))
                    or not _finite(target) or not 0 < target <= CONTRACT["maximum_horizontal_error_metres"]):
                errors.append(f"{context}: numerical budget exceeds successful-row contract")
    for operation in registry.get("coordinate_operations", []):
        for profile in operation.get("profiles", []):
            if "domain" in profile or not _coordinate_limits(profile.get("implementation_limits"), operation.get("family")):
                errors.append(f"{profile.get('id')}: invalid coordinate implementation limits or provenance")
    return errors
