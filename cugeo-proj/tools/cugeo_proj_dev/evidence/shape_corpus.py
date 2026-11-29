# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution shapes derived from the operation registry and their input corpus.

A shape names one transformer construction and direction. Inputs are
deterministic for a shape, row count and fingerprint flag.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Sequence

CORPUS_SEED = 20_260_928


class ShapeBaselineError(RuntimeError):
    pass



@dataclasses.dataclass(frozen=True)
class Shape:
    id: str
    kind: str
    family: str
    profile: str
    direction: str
    source: str
    target: str
    domain: tuple[tuple[float, float], tuple[float, float]]
    options: tuple[tuple[str, Any], ...] = ()
    host_timing: bool = False

    def option(self, name: str, default: Any = None) -> Any:
        return dict(self.options).get(name, default)



def _crs_code(value: str) -> str:
    """Drop registry qualifiers such as "promoted to 3D" from an EPSG code."""

    return value.split()[0] if value.startswith("EPSG:") else value



def _area_of_use(pyproj: Any, crs: str) -> tuple[tuple[float, float], tuple[float, float]]:
    area = pyproj.CRS(_crs_code(crs)).area_of_use
    if area is None:
        return (-180.0, 180.0), (-80.0, 80.0)
    return (area.west, area.east), (area.south, area.north)



def projection_shapes(registry: dict[str, Any]) -> list[Shape]:
    """Derive one shape per registry projection profile and direction."""

    from ..qualification.native_profiles import pairs as qualification

    shapes: list[Shape] = []
    seen_families: set[tuple[str, str]] = set()
    for operation in registry["operations"]:
        family = operation["family"]
        for profile in operation["profiles"]:
            for direction in ("forward", "inverse"):
                pairs = qualification.concrete_pairs(family, profile, direction)
                if not pairs:
                    continue
                chosen = [pairs[0]]
                if profile["id"] == "wgs84-utm":
                    chosen = [
                        pair
                        for pair in pairs
                        if _crs_code(pair.target if direction == "forward" else pair.source)
                        in ("EPSG:32631", "EPSG:32731")
                    ]
                for pair in chosen:
                    intervals, latitude = qualification.geographic_intervals(pair)
                    projected = pair.target if direction == "forward" else pair.source
                    host = (family, direction) not in seen_families
                    seen_families.add((family, direction))
                    shapes.append(
                        Shape(
                            id=f"projection:{profile['id']}:{projected}:{direction}",
                            kind="projection",
                            family=family,
                            profile=profile["id"],
                            direction=direction,
                            source=pair.source,
                            target=pair.target,
                            domain=(intervals[0], latitude),
                            host_timing=host,
                        )
                    )
    return shapes



def composed_shapes(projections: Sequence[Shape]) -> list[Shape]:
    """Compose UTM zone 31N inverse with one forward shape per other artifact family."""

    utm = next(
        shape
        for shape in projections
        if shape.profile == "wgs84-utm"
        and shape.direction == "inverse"
        and shape.source == "EPSG:32631"
    )
    result = []
    families: set[str] = set()
    for shape in projections:
        if shape.direction != "forward" or shape.family in families:
            continue
        if shape.profile == "wgs84-utm":
            continue
        families.add(shape.family)
        (west, east), (south, north) = shape.domain
        overlap = ((max(west, 0.0), min(east, 6.0)), (max(south, 0.0), min(north, 84.0)))
        if overlap[0][0] >= overlap[0][1] or overlap[1][0] >= overlap[1][1]:
            continue
        result.append(
            Shape(
                id=f"composed:{utm.source}:{shape.target}",
                kind="projection",
                family=f"composed-{shape.family}",
                profile=f"{utm.profile}+{shape.profile}",
                direction="composed",
                source=utm.source,
                target=shape.target,
                domain=overlap,
            )
        )
    return result



def operation_shapes(registry: dict[str, Any], pyproj: Any) -> list[Shape]:
    """Derive Helmert, geocentric, and frame shapes from the registry."""

    shapes: list[Shape] = []
    for operation in registry["coordinate_operations"]:
        family = operation["family"]
        for profile in operation["profiles"]:
            source, target = profile["source"], profile["target"]
            for direction in profile["directions"]:
                if family == "helmert":
                    domain = _area_of_use(pyproj, source)
                    dynamic = 4 in profile.get("dimensions", [])
                    modes = ("fixed", "per-row") if dynamic else ("static",)
                    for mode in modes:
                        shapes.append(
                            Shape(
                                id=f"helmert:{profile['id']}:{direction}:{mode}",
                                kind="helmert",
                                family=family,
                                profile=profile["id"],
                                direction=direction,
                                source=source,
                                target=target,
                                domain=domain,
                                options=(("epoch_mode", mode),),
                            )
                        )
                elif family == "geocentric-conversion":
                    requested = (
                        (source, target) if direction == "forward" else (target, source)
                    )
                    shapes.append(
                        Shape(
                            id=f"geocentric:{profile['id']}:{direction}",
                            kind="geocentric",
                            family=family,
                            profile=profile["id"],
                            direction=direction,
                            source=_crs_code(requested[0]),
                            target=_crs_code(requested[1]),
                            domain=_area_of_use(pyproj, source),
                        )
                    )
                elif family == "frame-composition":
                    requested = (
                        (source, target) if direction == "forward" else (target, source)
                    )
                    shapes.append(
                        Shape(
                            id=f"frame:{profile['id']}:{direction}",
                            kind="frame",
                            family=family,
                            profile=profile["id"],
                            direction=direction,
                            source=_crs_code(requested[0]),
                            target=_crs_code(requested[1]),
                            domain=_area_of_use(pyproj, source),
                        )
                    )
    return shapes



def all_shapes(registry: dict[str, Any], pyproj: Any) -> list[Shape]:
    projections = projection_shapes(registry)
    return projections + composed_shapes(projections) + operation_shapes(registry, pyproj)



def _geographic_rows(
    shape: Shape, rows: int, seed: int, np: Any
) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    (west, east), (south, north) = shape.domain
    longitude = rng.uniform(west, east, rows)
    latitude = rng.uniform(south, north, rows)
    height = rng.uniform(-100.0, 3000.0, rows)
    return longitude, latitude, height



def _fingerprint_extras(np: Any) -> tuple[list[float], list[float]]:
    x = [float("nan"), 0.0, 1.0e30, -1.0e30, float("inf"), 181.0, -181.0, 0.0]
    y = [0.0, float("nan"), 0.0, 0.0, 0.0, 91.0, -91.0, float("-inf")]
    return x, y



def build_inputs(shape: Shape, rows: int, *, fingerprint: bool, pyproj: Any, np: Any) -> dict[str, Any]:
    """Return host inputs for ``shape`` in the source CRS."""

    seed = int.from_bytes(
        hashlib.sha256(f"{CORPUS_SEED}:{shape.id}:{rows}:{fingerprint}".encode()).digest()[:8],
        "little",
    )
    longitude, latitude, height = _geographic_rows(shape, rows, seed, np)
    source = _crs_code(shape.source)
    crs = pyproj.CRS(source)
    if crs.is_geographic:
        x, y, z = longitude, latitude, height
    else:
        geodetic = crs.geodetic_crs
        if crs.is_geocentric:
            geodetic = geodetic.to_3d()
        transformer = pyproj.Transformer.from_crs(geodetic, crs, always_xy=True)
        if crs.is_geocentric:
            x, y, z = transformer.transform(longitude, latitude, height)
        else:
            x, y = transformer.transform(longitude, latitude)
            z = height
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    z = np.ascontiguousarray(z, dtype=np.float64)
    valid = np.ones(rows, dtype=np.bool_)
    if fingerprint:
        extra_x, extra_y = _fingerprint_extras(np)
        x = np.concatenate([x, np.asarray(extra_x)])
        y = np.concatenate([y, np.asarray(extra_y)])
        z = np.concatenate([z, np.zeros(len(extra_x))])
        valid = np.concatenate([valid, np.ones(len(extra_x), dtype=np.bool_)])
        valid[::7] = False
    epoch = np.random.default_rng(seed + 1).uniform(2010.0, 2025.0, x.size)
    return {"x": x, "y": y, "z": z, "valid": valid, "epoch": epoch}



def _input_digest(inputs: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(inputs):
        digest.update(key.encode())
        digest.update(inputs[key].tobytes())
    return digest.hexdigest()
