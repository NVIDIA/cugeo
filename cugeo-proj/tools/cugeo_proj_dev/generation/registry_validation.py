# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation of registry/operations.json before any file is generated from it.

``validate_registry`` and ``validate_coordinate_registry`` return error messages;
an empty list means valid.
"""

from __future__ import annotations

from ..registry.contract import (
    FIELD_SCHEMA,
    coordinate_bounds_values,
    validate_coordinate_contract,
    without_absent_options,
)
from ..registry.operations import schema_errors

TARGET_PROJECTION_FAMILIES = (
    "tmerc",
    "webmerc",
    "merc",
    "eqc",
    "lcc",
    "aea",
    "cea",
    "laea",
    "stere",
    "ortho",
    "gnom",
    "aeqd",
    "sinu",
    "eqearth",
    "moll",
    "eck4",
    "eck6",
    "robin",
    "natearth",
    "omerc",
    "krovak",
    "geos",
    "sterea",
    "wintri",
)
COORDINATE_ROW_STATUSES = [
    "OK",
    "NULL_INPUT",
    "INVALID_INPUT",
    "OUT_OF_DOMAIN",
    "NUMERICAL_FAILURE",
]


def _exact_keys(context: str, value: object, expected: set[str]) -> list[str]:
    if not isinstance(value, dict):
        return [f"{context} must be an object"]
    missing = sorted(expected - value.keys())
    extra = sorted(value.keys() - expected)
    errors = [f"{context} is missing {key}" for key in missing]
    errors.extend(f"{context} has unknown field {key}" for key in extra)
    return errors


def _valid_bounds(value: object, *, intervals: bool = False) -> bool:
    values = value if intervals else [value]
    return (
        isinstance(values, list)
        and bool(values)
        and all(
            isinstance(bounds, list)
            and len(bounds) == 2
            and all(isinstance(item, (int, float)) for item in bounds)
            and bounds[0] <= bounds[1]
            for bounds in values
        )
    )


def validate_coordinate_registry(operations: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(operations, list):
        return ["registry coordinate_operations must be a list"]
    families = [item.get("family") for item in operations if isinstance(item, dict)]
    if (
        families.count("helmert") != 1
        or families.count("geocentric-conversion") != 1
        or families.count("frame-composition") != 1
        or len(families) != 3
    ):
        errors.append(
            "registry coordinate_operations must contain exact helmert, geocentric-conversion, and frame-composition families"
        )
        return errors
    by_family = {item["family"]: item for item in operations}
    helmert = by_family["helmert"]
    geocentric = by_family["geocentric-conversion"]
    frame = by_family["frame-composition"]
    operation_keys = {"family", "name", "status", "selection", "profiles"}
    errors.extend(_exact_keys("coordinate operation helmert", helmert, operation_keys))
    errors.extend(_exact_keys("coordinate operation geocentric-conversion", geocentric, operation_keys))
    errors.extend(_exact_keys("coordinate operation frame-composition", frame, operation_keys))
    for family, operation in by_family.items():
        if operation.get("status") not in {"implemented", "qualified"}:
            errors.append(f"coordinate operation {family} has invalid status")
        if not isinstance(operation.get("name"), str) or not operation["name"].strip():
            errors.append(f"coordinate operation {family} needs a name")
        selection = operation.get("selection")
        selection_keys = {
            "crs_promotion", "always_xy", "allow_ballpark", "allow_network",
            "retained_explain_fields",
        }
        errors.extend(_exact_keys(f"coordinate operation {family} selection", selection, selection_keys))
        expected_fields = [
            "selected_operation", "operation_definition",
            "raw_stages[].operation_authority", "raw_stages[].operation_code",
            "raw_stages[].method_authority", "raw_stages[].method_code",
            "proj_version", "proj_database_version",
        ]
        expected_promotion = (
            "explicit by profile: EPSG:4979 remains 3D; EPSG:4326, EPSG:3857, and EPSG:32631 surface profiles inject ellipsoidal height 0 metres"
            if family == "geocentric-conversion"
            else "source and target promoted to 3D"
        )
        if not isinstance(selection, dict) or (
            selection.get("crs_promotion") != expected_promotion
            or selection.get("always_xy") is not True
            or selection.get("allow_ballpark") is not False
            or selection.get("allow_network") is not False
            or selection.get("retained_explain_fields") != expected_fields
        ):
            errors.append(f"coordinate operation {family} has invalid PROJ selection/explain contract")

    helmert_profiles = helmert.get("profiles")
    if not isinstance(helmert_profiles, list) or len(helmert_profiles) != 4:
        errors.append("coordinate operation helmert must contain exactly 4 profiles")
        helmert_profiles = []
    expected_helmert = {
        "epsg-1840-qnd95-to-wgs84": {
            "source": "EPSG:4614 promoted to 3D", "target": "EPSG:4979",
            "operation": "DERIVED_FROM(EPSG):1840", "method": "EPSG:9606",
            "selected_raw_method": "EPSG:9606",
            "convention": "position-vector", "epoch_modes": ["static"], "dimensions": [3],
            "forward": [[[50.69, 51.68]], [24.55, 26.2], [-200000, 200000], None],
            "inverse": [[[50.689, 51.68]], [24.5506, 26.2008], [-200031, 199974], None],
            "delta": None,
            "pipeline": "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=intl step proj=helmert x=-119.4248 y=-303.65872 z=-11.00061 rx=1.164298 ry=0.174458 rz=1.096259 s=3.657065 convention=position_vector step inv proj=cart ellps=WGS84 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
        },
        "epsg-8048-gda94-to-gda2020": {
            "source": "EPSG:4283 promoted to 3D", "target": "EPSG:7843",
            "operation": "EPSG:8048", "method": "EPSG:9607",
            "selected_raw_method": "EPSG:9607",
            "convention": "coordinate-frame", "epoch_modes": ["static"], "dimensions": [3],
            "forward": [[[93.41, 173.34]], [-60.55, -8.47], [-200000, 200000], None],
            "inverse": [[[93.41, 173.341]], [-60.55, -8.4699], [-200001, 200001], None],
            "delta": None,
            "pipeline": "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=GRS80 step proj=helmert x=0.06155 y=-0.01087 z=-0.04019 rx=-0.0394924 ry=-0.0327221 rz=-0.0328979 s=-0.009994 convention=coordinate_frame step inv proj=cart ellps=GRS80 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
        },
        "epsg-7790-itrf2008-to-itrf2014": {
            "source": "EPSG:7911", "target": "EPSG:7912", "operation": "EPSG:7790",
            "method": "EPSG:1054", "selected_raw_method": "EPSG:1053", "convention": "position-vector",
            "epoch_modes": ["fixed", "per-row"], "dimensions": [3, 4],
            "forward": [[[-180, 180]], [-90, 90], [-200000, 200000], [1900, 2200]],
            "inverse": [[[-180, 180]], [-90, 90], [-200001, 200001], [1900, 2200]],
            "delta": 200,
            "pipeline": "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=GRS80 step proj=helmert x=-0.0016 y=-0.0019 z=-0.0024 rx=0 ry=0 rz=0 s=0.00002 dx=0 dy=0 dz=0.0001 drx=0 dry=0 drz=0 ds=-0.00003 t_epoch=2010 convention=position_vector step inv proj=cart ellps=GRS80 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
        },
        "epsg-8970-itrf2014-to-nad83-2011": {
            "source": "EPSG:7912", "target": "EPSG:6319", "operation": "EPSG:8970",
            "method": "EPSG:1057", "selected_raw_method": "EPSG:1056", "convention": "coordinate-frame",
            "epoch_modes": ["fixed", "per-row"], "dimensions": [3, 4],
            "forward": [[[-192.35, -63.88], [167.65, 180]], [14.92, 74.71], [-200000, 200000], [1900, 2200]],
            "inverse": [[[-180, -63.879], [167.649, 180]], [14.9199, 74.7101], [-200003, 200003], [1900, 2200]],
            "delta": 200,
            "pipeline": "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=GRS80 step proj=helmert x=1.0053 y=-1.90921 z=-0.54157 rx=0.02678138 ry=-0.00042027 rz=0.01093206 s=0.00036891 dx=0.00079 dy=-0.0006 dz=-0.00144 drx=0.00006667 dry=-0.00075744 drz=-0.00005133 ds=-0.00007201 t_epoch=2010 convention=coordinate_frame step inv proj=cart ellps=GRS80 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
        },
    }
    if {item.get("id") for item in helmert_profiles if isinstance(item, dict)} != set(expected_helmert):
        errors.append("coordinate operation helmert has an invalid profile set")
    expected_helmert_status = (
        "qualified"
        if helmert_profiles
        and all(item.get("status") == "qualified" for item in helmert_profiles if isinstance(item, dict))
        else "implemented"
    )
    if helmert.get("status") != expected_helmert_status:
        errors.append("coordinate operation helmert has inconsistent family status")
    helmert_keys = set(FIELD_SCHEMA["HelmertProfile"])
    domain_keys = set(FIELD_SCHEMA["HelmertImplementationBounds"])
    geographic_keys = set(FIELD_SCHEMA["GeographicInputBounds"])
    implementation_keys = {
        "id", "backend", "status", "artifact_manifest",
        "qualification_lanes", "qualification_records",
    }
    for profile in helmert_profiles:
        profile_id = profile.get("id", "<missing>") if isinstance(profile, dict) else "<missing>"
        context = f"coordinate Helmert profile {profile_id}"
        errors.extend(_exact_keys(context, profile, helmert_keys))
        expected = expected_helmert.get(profile_id)
        if not expected or not isinstance(profile, dict):
            continue
        for key in ("source", "target", "operation", "method", "selected_raw_method", "convention", "epoch_modes", "dimensions"):
            if profile.get(key) != expected[key]:
                errors.append(f"{context} has invalid exact {key}")
        if profile.get("status") not in {"implemented", "qualified"} or profile.get("scope") != "supported":
            errors.append(f"{context} has invalid status or scope")
        if profile.get("directions") != ["forward", "inverse"]:
            errors.append(f"{context} must contain exact forward and inverse directions")
        if profile.get("row_statuses") != COORDINATE_ROW_STATUSES:
            errors.append(f"{context} has invalid row-status contract")
        if profile.get("storage_dtype") != "float64" or profile.get("calculation_precision") != "float64":
            errors.append(f"{context} must use float64 storage and calculation")
        if profile.get("axis_semantics") != [
            "longitude degrees",
            "latitude degrees",
            "ellipsoidal height metres",
            "optional coordinate epoch decimal years",
        ]:
            errors.append(f"{context} must declare four axis semantics")
        if not isinstance(profile.get("qualification_cases"), list) or not profile["qualification_cases"]:
            errors.append(f"{context} must declare qualification cases")
        pipeline = profile.get("pipeline")
        if pipeline != expected["pipeline"]:
            errors.append(f"{context} has invalid exact pipeline")
        domain = coordinate_bounds_values(profile.get("implementation_limits", {}).get("bounds"), "helmert")
        required_domain_keys = domain_keys if expected["delta"] is not None else domain_keys - {"maximum_absolute_epoch_delta_years"}
        errors.extend(_exact_keys(f"{context} domain", domain, required_domain_keys))
        if isinstance(domain, dict):
            if domain.get("endpoints") != "inclusive" or domain.get("maximum_absolute_epoch_delta_years") != expected["delta"]:
                errors.append(f"{context} has invalid domain endpoint or epoch-delta semantics")
            for direction, expected_domain in (("forward_input", expected["forward"]), ("inverse_input", expected["inverse"])):
                value = domain.get(direction)
                required_geo = geographic_keys if expected_domain[3] is not None else geographic_keys - {"epoch_decimal_years"}
                errors.extend(_exact_keys(f"{context} {direction}", value, required_geo))
                if isinstance(value, dict):
                    actual_domain = [value.get("longitude_degrees"), value.get("latitude_degrees"), value.get("height_metres"), value.get("epoch_decimal_years")]
                    if actual_domain != expected_domain or not _valid_bounds(actual_domain[0], intervals=True) or not _valid_bounds(actual_domain[1]) or not _valid_bounds(actual_domain[2]):
                        errors.append(f"{context} has invalid exact {direction} bounds")
        implementation = profile.get("implementation")
        errors.extend(_exact_keys(f"{context} implementation", implementation, implementation_keys))
        if isinstance(implementation, dict) and (
            implementation.get("id") != "cuda-c-helmert-fp64-v1"
            or implementation.get("backend") != "cuda-c"
            or implementation.get("artifact_manifest") != "artifacts/cuda/helmert_manifest.json"
        ):
            errors.append(f"{context} has invalid implementation identity")
        _validate_coordinate_budget_and_status(profile, context, errors)

    geocentric_profiles = geocentric.get("profiles")
    if not isinstance(geocentric_profiles, list) or len(geocentric_profiles) != 4:
        errors.append("coordinate operation geocentric-conversion must contain exactly 4 profiles")
        geocentric_profiles = []
    expected_geocentric_status = (
        "qualified"
        if geocentric_profiles
        and all(item.get("status") == "qualified" for item in geocentric_profiles if isinstance(item, dict))
        else "implemented"
    )
    if geocentric.get("status") != expected_geocentric_status:
        errors.append("coordinate operation geocentric-conversion has inconsistent family status")
    geocentric_keys = set(FIELD_SCHEMA["GeocentricProfile"])
    expected_geocentric_domain_3d = {
        "endpoints": "inclusive",
        "forward_input": {
            "longitude_degrees": [[-180, 180]],
            "latitude_degrees": [-90, 90],
            "height_metres": [-200000, 200000],
        },
        "inverse_input": {
            "x_metres": [-6578137, 6578137],
            "y_metres": [-6578137, 6578137],
            "z_metres": [-6556752.314245179, 6556752.314245179],
            "radius_metres": [6156752.314245179, 6578137],
            "recovered_height_metres": [-200000, 200000],
        },
    }
    expected_geocentric_axes_3d = {
        "forward_input": [
            "longitude degrees", "latitude degrees", "ellipsoidal height metres",
        ],
        "forward_output": [
            "geocentric X metres", "geocentric Y metres", "geocentric Z metres",
        ],
    }
    expected_geocentric_pipelines_3d = {
        "forward": "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=WGS84",
        "inverse": "proj=pipeline step inv proj=cart ellps=WGS84 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m",
    }
    for profile in geocentric_profiles:
        errors.extend(_exact_keys("coordinate geocentric profile", profile, geocentric_keys))
        if not isinstance(profile, dict):
            continue
        common_invalid = (
            profile.get("status") not in {"implemented", "qualified"}
            or profile.get("scope") != "supported"
            or profile.get("target") != "EPSG:4978"
            or profile.get("axis_semantics", {}).get("forward_output") != [
                "geocentric X metres", "geocentric Y metres", "geocentric Z metres",
            ]
            or profile.get("ellipsoid") != {
                "name": "WGS 84",
                "semi_major_metres": 6378137,
                "inverse_flattening": 298.257223563,
            }
            or profile.get("storage_dtype") != "float64"
            or profile.get("calculation_precision") != "float64"
            or profile.get("row_statuses") != COORDINATE_ROW_STATUSES
            or not isinstance(profile.get("qualification_cases"), list)
            or not profile.get("qualification_cases")
        )
        if profile.get("id") == "epsg-4979-to-epsg-4978":
            profile_invalid = (
                profile.get("source") != "EPSG:4979"
                or profile.get("method") != "EPSG:9602"
                or profile.get("operation") != "Conversion from WGS 84 (geog3D) to WGS 84 (geocentric)"
                or profile.get("dimensions") != [3]
                or profile.get("directions") != ["forward", "inverse"]
                or profile.get("axis_semantics") != expected_geocentric_axes_3d
                or without_absent_options(profile.get("pipelines"), ("inverse",)) != without_absent_options(expected_geocentric_pipelines_3d, ("inverse",))
                or coordinate_bounds_values(profile.get("implementation_limits", {}).get("bounds"), "geocentric-conversion") != coordinate_bounds_values(expected_geocentric_domain_3d, "geocentric-conversion")
            )
        elif profile.get("id") == "epsg-4326-height-zero-to-epsg-4978":
            profile_invalid = (
                profile.get("source") != "EPSG:4326 plus explicit ellipsoidal height 0 metres"
                or profile.get("method") != "EPSG:9602"
                or profile.get("operation") != "Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)"
                or profile.get("dimensions") != [2]
                or profile.get("directions") != ["forward"]
                or profile.get("axis_semantics") != {
                    "forward_input": ["longitude degrees", "latitude degrees"],
                    "forward_output": [
                        "geocentric X metres", "geocentric Y metres", "geocentric Z metres",
                    ],
                }
                or without_absent_options(profile.get("pipelines"), ("inverse",)) != without_absent_options({
                    "forward": "proj=pipeline step proj=unitconvert xy_in=deg xy_out=rad step proj=cart ellps=WGS84",
                    "inverse": None,
                }, ("inverse",))
                or coordinate_bounds_values(profile.get("implementation_limits", {}).get("bounds"), "geocentric-conversion") != coordinate_bounds_values({
                    "endpoints": "inclusive",
                    "forward_input": {
                        "longitude_degrees": [[-180, 180]],
                        "latitude_degrees": [-90, 90],
                        "height_metres": [0, 0],
                    },
                    "inverse_input": None,
                }, "geocentric-conversion")
            )
        elif profile.get("id") == "epsg-3857-height-zero-to-epsg-4978":
            profile_invalid = (
                profile.get("source") != "EPSG:3857 plus explicit ellipsoidal height 0 metres"
                or profile.get("method") != "INVERSE(EPSG):1024 + EPSG:9602"
                or profile.get("operation") != "Inverse of Popular Visualisation Pseudo-Mercator + Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)"
                or profile.get("dimensions") != [2]
                or profile.get("directions") != ["forward"]
                or profile.get("axis_semantics") != {
                    "forward_input": ["easting metres", "northing metres"],
                    "forward_output": [
                        "geocentric X metres", "geocentric Y metres", "geocentric Z metres",
                    ],
                }
                or without_absent_options(profile.get("pipelines"), ("inverse",)) != without_absent_options({
                    "forward": "proj=pipeline step inv proj=webmerc lat_0=0 lon_0=0 x_0=0 y_0=0 ellps=WGS84 step proj=cart ellps=WGS84",
                    "inverse": None,
                }, ("inverse",))
                or coordinate_bounds_values(profile.get("implementation_limits", {}).get("bounds"), "geocentric-conversion") != coordinate_bounds_values({
                    "endpoints": "inclusive",
                    "forward_input": {
                        "x_metres": [-20037508.342789244, 20037508.342789244],
                        "y_metres": [-20037508.342789248, 20037508.342789248],
                        "height_metres": [0, 0],
                    },
                    "inverse_input": None,
                }, "geocentric-conversion")
            )
        elif profile.get("id") == "epsg-32631-height-zero-to-epsg-4978":
            profile_invalid = (
                profile.get("source") != "EPSG:32631 plus explicit ellipsoidal height 0 metres"
                or profile.get("method") != "INVERSE(EPSG):9807 + EPSG:9602"
                or profile.get("operation") != "Inverse of UTM zone 31N + Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)"
                or profile.get("dimensions") != [2]
                or profile.get("directions") != ["forward"]
                or profile.get("axis_semantics") != {
                    "forward_input": ["easting metres", "northing metres"],
                    "forward_output": [
                        "geocentric X metres", "geocentric Y metres", "geocentric Z metres",
                    ],
                }
                or without_absent_options(profile.get("pipelines"), ("inverse",)) != without_absent_options({
                    "forward": "proj=pipeline step inv proj=utm zone=31 ellps=WGS84 step proj=cart ellps=WGS84",
                    "inverse": None,
                }, ("inverse",))
                or coordinate_bounds_values(profile.get("implementation_limits", {}).get("bounds"), "geocentric-conversion") != coordinate_bounds_values({
                    "endpoints": "inclusive",
                    "forward_input": {
                        "height_metres": [0, 0],
                    },
                    "inverse_input": None,
                }, "geocentric-conversion")
            )
        else:
            profile_invalid = True
        if common_invalid or profile_invalid:
            errors.append("coordinate geocentric profile has invalid exact identity, pipeline, axes, or domain")
        implementation = profile.get("implementation")
        expected_implementation_keys = implementation_keys | (
            {"components"}
            if profile.get("id") in {
                "epsg-3857-height-zero-to-epsg-4978",
                "epsg-32631-height-zero-to-epsg-4978",
            }
            else set()
        )
        errors.extend(_exact_keys("coordinate geocentric implementation", implementation, expected_implementation_keys))
        if isinstance(implementation, dict) and (
            implementation.get("id") != "cuda-c-geocentric-fp64-v1"
            or implementation.get("backend") != "cuda-c"
            or implementation.get("artifact_manifest") != "artifacts/cuda/geocentric_manifest.json"
            or implementation.get("components")
            != (
                ["cuda-c-cylindrical-fp64-v1", "cuda-c-geocentric-fp64-v1"]
                if profile.get("id") == "epsg-3857-height-zero-to-epsg-4978"
                else ["cuda-c-poder-engsager6-v2", "cuda-c-geocentric-fp64-v1"]
                if profile.get("id") == "epsg-32631-height-zero-to-epsg-4978"
                else None
            )
        ):
            errors.append("coordinate geocentric profile has invalid implementation identity")
        _validate_coordinate_budget_and_status(profile, "coordinate geocentric profile", errors)

    frame_profiles = frame.get("profiles")
    if not isinstance(frame_profiles, list) or len(frame_profiles) != 1:
        errors.append("coordinate operation frame-composition must contain exactly 1 profile")
        return errors
    profile = frame_profiles[0]
    expected_frame_status = "qualified" if isinstance(profile, dict) and profile.get("status") == "qualified" else "implemented"
    if frame.get("status") != expected_frame_status:
        errors.append("coordinate operation frame-composition has inconsistent family status")
    frame_keys = set(FIELD_SCHEMA["FrameProfile"])
    errors.extend(_exact_keys("coordinate frame profile", profile, frame_keys))
    if not isinstance(profile, dict):
        return errors
    expected_stages = {
        "forward": [
            {"kind": "projection", "operation": "EPSG:19919", "method": "EPSG:9807", "direction": "inverse"},
            {"kind": "geodetic-frame-transform", "operation": "DERIVED_FROM(EPSG):1840", "method": "EPSG:9606", "direction": "forward"},
            {"kind": "projection", "operation": "EPSG:16039", "method": "EPSG:9807", "direction": "forward"},
        ],
        "inverse": [
            {"kind": "projection", "operation": "EPSG:16039", "method": "EPSG:9807", "direction": "inverse"},
            {"kind": "geodetic-frame-transform", "operation": "DERIVED_FROM(EPSG):1840", "method": "EPSG:9606", "direction": "inverse"},
            {"kind": "projection", "operation": "EPSG:19919", "method": "EPSG:9807", "direction": "forward"},
        ],
    }
    expected_frame_domain = {
        "endpoints": "inclusive",
        "forward_input": {"x_metres": [146638.75328730507, 246944.28939662225], "y_metres": [311076.6402514785, 493969.6531147308], "height_metres": [-200000, 200000]},
        "inverse_input": {"x_metres": [468521.62963301654, 568795.3077858874], "y_metres": [2715194.691324701, 2898092.8430499462], "height_metres": [-200030.71127295776, 199973.794545956]},
        "inverse_input_is_forward_image_envelope": True,
        "rectangle_membership_guaranteed": False,
    }
    if (
        profile.get("id") != "epsg-2932-to-epsg-32639-height"
        or profile.get("source") != "EPSG:2932 promoted to 3D"
        or profile.get("target") != "EPSG:32639 promoted to 3D"
        or profile.get("dimensions") != [3]
        or profile.get("directions") != ["forward", "inverse"]
        or profile.get("selected_operation") != "EPSG:19919 inverse -> DERIVED_FROM(EPSG):1840 forward -> EPSG:16039 forward"
        or profile.get("pipelines") != expected_stages
        or profile.get("implementation_limits", {}).get("bounds") != expected_frame_domain
        or profile.get("row_statuses") != COORDINATE_ROW_STATUSES
        or profile.get("status") not in {"implemented", "qualified"}
        or profile.get("scope") != "supported"
        or profile.get("axis_semantics") != ["projected x metres", "projected y metres", "ellipsoidal height metres"]
        or profile.get("storage_dtype") != "float64"
        or profile.get("calculation_precision") != "float64"
        or not isinstance(profile.get("qualification_cases"), list)
        or not profile.get("qualification_cases")
    ):
        errors.append("coordinate frame profile has invalid exact identity, pipelines, or domains")
    implementation = profile.get("implementation")
    errors.extend(_exact_keys("coordinate frame implementation", implementation, implementation_keys | {"components"}))
    if isinstance(implementation, dict) and (
        implementation.get("id") != "cuda-c-frame-composition-fp64-v1"
        or implementation.get("backend") != "cuda-c"
        or implementation.get("artifact_manifest") != "artifacts/cuda/frame_manifest.json"
        or implementation.get("components") != ["cuda-c-tmerc-general-fp64-v1", "cuda-c-helmert-fp64-v1", "cuda-c-poder-engsager6-v2"]
    ):
        errors.append("coordinate frame profile has invalid implementation identity")
    _validate_coordinate_budget_and_status(profile, "coordinate frame profile", errors)
    return errors


def _validate_coordinate_budget_and_status(profile: dict, context: str, errors: list[str]) -> None:
    budget = profile.get("numerical_budget")
    errors.extend(_exact_keys(f"{context} numerical_budget", budget, {"status", "maximum_horizontal_error_metres", "maximum_vertical_error_metres"}))
    implementation = profile.get("implementation")
    if not isinstance(budget, dict) or not isinstance(implementation, dict):
        return
    for name in ("maximum_horizontal_error_metres", "maximum_vertical_error_metres"):
        value = budget.get(name)
        if not isinstance(value, (int, float)) or value != 1e-6:
            errors.append(f"{context} has invalid {name}")
    expected = "qualified" if profile.get("status") == "qualified" else "implemented-unqualified"
    if budget.get("status") != expected or implementation.get("status") != expected:
        errors.append(f"{context} has inconsistent profile, budget, or implementation status")
    for field in ("qualification_lanes", "qualification_records"):
        value = implementation.get(field)
        if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
            errors.append(f"{context} implementation has invalid {field}")
        elif profile.get("status") == "qualified" and not value:
            errors.append(f"{context} qualified implementation needs non-empty {field}")
        elif profile.get("status") != "qualified" and value:
            errors.append(f"{context} unqualified implementation cannot claim {field}")
    if profile.get("fallback") != "forbidden":
        errors.append(f"{context} must forbid fallback")


def validate_registry(registry: dict) -> list[str]:
    errors: list[str] = validate_coordinate_contract(registry)
    errors.extend(schema_errors(registry))

    targets = registry.get("target_families", [])
    if len(targets) != len(set(targets)):
        errors.append("registry target_families contains duplicate IDs")
    if set(targets) != set(TARGET_PROJECTION_FAMILIES) or len(targets) != 24:
        errors.append(
            "registry target_families must contain exactly the 24 port families"
        )

        if disposition.get("status") == "rejected" and (
            disposition.get("adopted") or disposition.get("implementations")
        ):
            errors.append(
                f"rejected non-projection disposition {disposition_id} cannot be adopted or implemented"
            )
        if disposition.get("status") == "experimental-private" and (
            not disposition.get("adopted") or not disposition.get("implementations")
        ):
            errors.append(
                f"experimental-private non-projection disposition {disposition_id} needs an adopted implementation"
            )

    errors.extend(validate_coordinate_registry(registry.get("coordinate_operations")))

    operations = registry.get("operations", [])
    families = [operation.get("family") for operation in operations]
    if len(families) != len(set(families)):
        errors.append("registry operations contains duplicate family IDs")
    if set(families) != set(TARGET_PROJECTION_FAMILIES) or len(families) != 24:
        errors.append("registry operations must represent exactly the 24 port families")

    for operation in operations:
        family = operation.get("family", "<missing>")
        if operation.get("status") not in {
            "planned",
            "repair-required",
            "implemented",
            "qualified",
        }:
            errors.append(
                f"operation {family} has invalid status {operation.get('status')}"
            )
        if not operation.get("method", {}).get("proj_aliases"):
            errors.append(f"operation {family} has no accepted PROJ aliases")
        profiles = operation.get("profiles", [])
        profile_ids = [profile.get("id") for profile in profiles]
        if not profiles:
            errors.append(f"operation {family} has no profiles")
        if len(profile_ids) != len(set(profile_ids)):
            errors.append(f"operation {family} has duplicate profile IDs")
        for profile in profiles:
            profile_id = profile.get("id", "<missing>")
            if profile.get("status") not in {
                "planned",
                "repair-required",
                "implemented",
                "qualified",
                "unsupported",
            }:
                errors.append(
                    f"profile {profile_id} has invalid status {profile.get('status')}"
                )
            if profile.get("status") == "unsupported":
                if profile.get("scope") != "unsupported":
                    errors.append(
                        f"unsupported profile {profile_id} must use unsupported scope"
                    )
                if profile.get("implementations"):
                    errors.append(
                        f"unsupported profile {profile_id} cannot advertise implementations"
                    )
                reason = profile.get("unsupported_reason")
                if not isinstance(reason, dict) or not reason:
                    errors.append(
                        f"unsupported profile {profile_id} needs a non-empty unsupported_reason object"
                    )
                else:
                    for field in (
                        "code",
                        "category",
                        "operation_selection",
                        "fallback",
                    ):
                        if not reason.get(field):
                            errors.append(
                                f"unsupported profile {profile_id} needs non-empty unsupported_reason.{field}"
                            )
            elif profile.get("scope") == "unsupported":
                errors.append(
                    f"profile {profile_id}: unsupported scope requires unsupported status"
                )
            elif profile.get("unsupported_reason") is not None:
                errors.append(
                    f"profile {profile_id} provides unsupported_reason without unsupported status"
                )
            if profile.get("scope") == "port-target-only":
                if profile.get("implementations"):
                    errors.append(f"port target {profile_id} claims an implementation")
                if profile.get("status") in {"implemented", "qualified"}:
                    errors.append(
                        f"port target {profile_id} claims {profile['status']} status"
                    )
            if (
                profile.get("status") == "qualified"
                and profile.get("scope") != "supported"
            ):
                errors.append(
                    f"qualified profile {profile_id} is not in supported scope"
                )
            for implementation in profile.get("implementations", []):
                if implementation.get("status") not in {
                    "implemented-unqualified",
                    "qualified",
                }:
                    errors.append(
                        f"implementation {implementation.get('id')} has invalid status "
                        f"{implementation.get('status')}"
                    )
                if (
                    implementation.get("status") == "qualified"
                    and profile.get("status") != "qualified"
                ):
                    errors.append(
                        f"qualified implementation {implementation.get('id')} belongs to "
                        f"unqualified profile {profile_id}"
                    )
    return errors
