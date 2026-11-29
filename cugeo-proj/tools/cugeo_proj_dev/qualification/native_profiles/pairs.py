# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Concrete CRS pairs of the registry 2D profiles, their row containers and domains.

A concrete pair is one source and target CRS of one profile and direction.
Domain helpers read the registry implementation limits and PROJ-explained
bounds in degrees or projected units; they define corpus samples, not PROJ
computational acceptance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import pathlib
import re
from typing import Any, Sequence

import numpy as np

from ...oracle.native_profiles import oracle_transforms
from ...paths import ROOT
from ...registry.operations import RegistryError, load_operations
from ..identity import QualificationError

DEFAULT_REGISTRY = ROOT / "registry/operations.json"
DEFAULT_SEED = 20_260_912
DEFAULT_RANDOM_ROWS = 256
ONE_MICROMETRE = 1e-6
WORLD_FAMILIES = {"eqearth", "moll", "eck4", "eck6", "natearth"}
AZIMUTHAL_FAMILIES = {"ortho", "gnom", "aeqd"}
STATUS_NAMES = {
    0: "OK",
    1: "NULL_INPUT",
    2: "INVALID_INPUT",
    3: "OUT_OF_DOMAIN",
    4: "NUMERICAL_FAILURE",
}


@dataclasses.dataclass(frozen=True)
class ConcretePair:
    family: str
    profile_id: str
    registry_status: str
    scope: str
    direction: str
    source: str
    target: str
    profile: dict[str, Any]


@dataclasses.dataclass
class Corpus:
    x: list[float] = dataclasses.field(default_factory=list)
    y: list[float] = dataclasses.field(default_factory=list)
    valid: list[bool] = dataclasses.field(default_factory=list)
    expected_status: list[int] = dataclasses.field(default_factory=list)
    expected_x: list[float] = dataclasses.field(default_factory=list)
    expected_y: list[float] = dataclasses.field(default_factory=list)
    category: list[str] = dataclasses.field(default_factory=list)
    oracle_findings: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def append(
        self,
        x: float,
        y: float,
        *,
        valid: bool,
        status: int,
        category: str,
        expected: tuple[float, float] = (math.nan, math.nan),
    ) -> None:
        self.x.append(float(x))
        self.y.append(float(y))
        self.valid.append(bool(valid))
        self.expected_status.append(int(status))
        self.expected_x.append(float(expected[0]))
        self.expected_y.append(float(expected[1]))
        self.category.append(category)


def stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256("\0".join(parts).encode()).digest()
    return seed ^ int.from_bytes(digest[:8], "little")


def load_registry(path: pathlib.Path) -> dict[str, Any]:
    try:
        return load_operations(path)
    except RegistryError as error:
        raise QualificationError(str(error)) from error


def _expand_crs_specification(value: Any) -> list[str]:
    if isinstance(value, str):
        match = re.fullmatch(r"EPSG:(\d+)-(\d+)", value)
        if match:
            first, last = (int(part) for part in match.groups())
            if first > last:
                raise QualificationError(f"reversed CRS range: {value}")
            return [f"EPSG:{code}" for code in range(first, last + 1)]
        return [value]
    if isinstance(value, dict):
        result: list[str] = []
        for item in value.values():
            result.extend(_expand_crs_specification(item))
        return result
    raise QualificationError(f"unsupported CRS specification: {value!r}")


def concrete_pairs(
    family: str, profile: dict[str, Any], direction: str
) -> list[ConcretePair]:
    if direction not in profile.get("directions", []):
        return []
    source = profile.get("source")
    target_specification = profile.get("target", profile.get("targets"))
    if not isinstance(source, str) or target_specification is None:
        raise QualificationError(f"{profile.get('id')}: missing source or target CRS")
    targets = _expand_crs_specification(target_specification)
    result = []
    for target in targets:
        if direction == "forward":
            requested_source, requested_target = source, target
        else:
            requested_source, requested_target = target, source
        result.append(
            ConcretePair(
                family=family,
                profile_id=profile["id"],
                registry_status=profile.get("status", "unknown"),
                scope=profile.get("scope", "unknown"),
                direction=direction,
                source=requested_source,
                target=requested_target,
                profile=profile,
            )
        )
    return result


def _oracle_transforms(pair: ConcretePair, pyproj: Any) -> tuple[Any, Any, Any]:
    return oracle_transforms(pair, pyproj, error_type=QualificationError)


def _numeric_bounds(
    mapping: dict[str, Any], names: Sequence[str]
) -> tuple[float, float] | None:
    for name in names:
        value = mapping.get(name)
        if (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(item, (int, float)) for item in value)
        ):
            lower, upper = float(value[0]), float(value[1])
            if math.isfinite(lower) and math.isfinite(upper) and lower <= upper:
                return lower, upper
    return None


def _numeric_intervals(mapping: dict[str, Any], name: str) -> list[tuple[float, float]]:
    value = mapping.get(name)
    candidates = value.get("union") if isinstance(value, dict) else [value]
    if not isinstance(candidates, list):
        return []
    intervals = []
    for candidate in candidates:
        if (
            isinstance(candidate, list)
            and len(candidate) == 2
            and all(isinstance(item, (int, float)) for item in candidate)
        ):
            lower, upper = float(candidate[0]), float(candidate[1])
            if math.isfinite(lower) and math.isfinite(upper) and lower <= upper:
                intervals.append((lower, upper))
    return sorted(intervals)


def _utm_zone_and_hemisphere(target: str) -> tuple[int, bool] | None:
    """The zone and hemisphere of a WGS 84 (326zz, 327zz) or NAD83 (269zz)
    UTM CRS."""

    match = re.fullmatch(r"EPSG:(326|327|269)(\d{2})", target)
    if not match:
        return None
    zone = int(match.group(2))
    return (zone, match.group(1) == "327") if 1 <= zone <= 60 else None


# UTM zone profiles. Their sampled forward domain is the zone central meridian
# +/- the zone delta of their validation sample bounds.
UTM_PROFILES = frozenset({"wgs84-utm", "grs80-utm"})


def geographic_intervals(
    pair: ConcretePair,
) -> tuple[list[tuple[float, float]], tuple[float, float]]:
    profile = pair.profile
    if profile["id"] in UTM_PROFILES:
        projected = pair.target if pair.direction == "forward" else pair.source
        parsed = _utm_zone_and_hemisphere(projected)
        if parsed is None:
            raise QualificationError(f"could not derive UTM zone from {projected}")
        zone, south = parsed
        domain = profile["validation_sample_bounds"]
        delta = _numeric_bounds(domain, ("zone_delta_degrees",))
        latitude = _numeric_bounds(
            domain,
            ("latitude_south_degrees" if south else "latitude_north_degrees",),
        )
        if delta is None or latitude is None:
            raise QualificationError(f"{profile['id']} registry domain is incomplete")
        centre = -183.0 + 6.0 * zone
        return [(centre + delta[0], centre + delta[1])], latitude

    forward = (profile.get("implementation_limits") or {}).get("forward", {})
    longitude = []
    for key in ("longitude_degrees", "longitude_representation_degrees"):
        longitude = _numeric_intervals(forward, key)
        if longitude:
            break
    latitude = _numeric_bounds(forward, ("latitude_degrees",))
    if not longitude or latitude is None:
        raise QualificationError(
            f"{profile['id']}: numeric forward domain is incomplete"
        )
    return longitude, latitude


def geographic_bounds(
    pair: ConcretePair,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the envelope used by callers that only need display bounds."""
    longitude, latitude = geographic_intervals(pair)
    return (longitude[0][0], longitude[-1][1]), latitude


def inverse_bounds(
    profile: dict[str, Any],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    inverse = (profile.get("implementation_limits") or {}).get("inverse", {})
    x_bounds = _numeric_bounds(
        inverse, ("easting_metres", "x_metres", "x_native_units")
    )
    y_bounds = _numeric_bounds(
        inverse, ("northing_metres", "y_metres", "y_native_units")
    )
    if x_bounds is None or y_bounds is None:
        return None
    return x_bounds, y_bounds


def explained_inverse_bounds(
    identity: dict[str, Any],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    domain = (identity.get("implementation_limits") or {}).get("parameters", {})
    if not isinstance(domain, dict):
        return None
    x_bounds = _numeric_bounds(
        domain, ("inverse_easting_metres", "inverse_x_native_units")
    )
    y_bounds = _numeric_bounds(
        domain, ("inverse_northing_metres", "inverse_y_native_units")
    )
    if x_bounds is None or y_bounds is None:
        return None
    return x_bounds, y_bounds


def _inside(value: float, bounds: tuple[float, float]) -> bool:
    return math.isfinite(value) and bounds[0] <= value <= bounds[1]


def _snap_oracle_boundary(
    value: float, bounds: tuple[float, float], maximum_ulps: int = 8
) -> float:
    """Snap a finite PROJ round-trip result just outside a declared boundary."""
    if not math.isfinite(value) or _inside(value, bounds):
        return value
    boundary = bounds[0] if value < bounds[0] else bounds[1]
    tolerance = maximum_ulps * math.ulp(boundary if boundary != 0.0 else 1.0)
    return boundary if abs(value - boundary) <= tolerance else value


def _inside_any(value: float, intervals: Sequence[tuple[float, float]]) -> bool:
    return any(_inside(value, interval) for interval in intervals)


def _utm_delta(longitude: float, centre: float) -> float:
    delta = math.fmod(longitude - centre + 180.0, 360.0)
    if delta < 0.0:
        delta += 360.0
    return delta - 180.0


def _utm_adjacent_outside(boundary: float, centre: float, toward: float) -> float:
    """Find a minimal arithmetic perturbation that survives delta normalization."""
    candidate = float(np.nextafter(boundary, toward))
    if abs(_utm_delta(candidate, centre)) > 3.0:
        return candidate
    direction = -1.0 if toward < boundary else 1.0
    step = max(math.ulp(boundary), math.ulp(boundary - centre + 180.0))
    for _ in range(64):
        candidate = boundary + direction * step
        if abs(_utm_delta(candidate, centre)) > 3.0:
            return candidate
        step *= 2.0
    raise QualificationError("could not construct an adjacent UTM zone-boundary row")


def _next_inside(lower: float, upper: float) -> tuple[float, float]:
    return np.nextafter(lower, upper).item(), np.nextafter(upper, lower).item()


def _oracle_transform(
    transformer: Any, x: Sequence[float], y: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    out_x, out_y = transformer.transform(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        errcheck=False,
    )
    return np.asarray(out_x, dtype=np.float64), np.asarray(out_y, dtype=np.float64)


def _fixed_parameter(profile: dict[str, Any], identifier: str, default: float) -> float:
    for parameter in profile.get("parameters", []):
        if parameter.get("id") == identifier and parameter.get("presence") == "fixed":
            value = parameter.get("value")
            if isinstance(value, (int, float)):
                return float(value)
    return default


def _required_domain_number(
    profile: dict[str, Any], direction: str, name: str
) -> float:
    value = (profile.get("implementation_limits") or {}).get(direction, {}).get(name)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise QualificationError(
            f"{profile['id']}: {direction} domain requires finite numeric {name}"
        )
    return float(value)
