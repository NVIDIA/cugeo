# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native L1B calibration, physical ortho and surface-reflectance composition.

The source-only ortho APIs remain experimental. Native SAFE/DEM preparation
supplies spatial geometry; atmospheric choices remain explicit. Runtime pixels
use cuGeo quality/DN decode, calibration, warp, correction and encoding.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native_ortho"))
from cugeo.raster.diagnostics import PixelStatus
from cugeo.raster.extensions.sentinel2.surface_reflectance import (
    AtmosphericCoefficients,
    BandCalibration,
    correct_surface,
    correction_workspace_bytes,
    encode_l2a,
    l1b_to_reflectance,
    quality_validity,
    source_illumination,
    source_illumination_workspace_bytes,
    terrain_coefficients,
    toa_to_surface,
)
from geometry import NativeGeometry
from granule import GranuleSession
from lut_resources import LutResources
from operation import _Operation
from physical.bands import band as band_info
from prepared_tables import PreparedSen2CorTables
from resource_identity import checked_inputs
from warp import Destination


@dataclass(frozen=True)
class OutputDemand:
    """Source-only output selection, validated before resource work.

    Modes are unique nearest/bilinear names. Materializations require physical
    Float32 surface, optionally UInt16 encoded DN. Diagnostics retain auxiliary
    arrays for selected modes; they imply neither encoding nor another mode.
    Wrong types raise TypeError; empty, duplicate or unknown choices and
    encoded-only requests raise ValueError. Defaults preserve all diagnostics.
    """

    resampling: tuple[str, ...] = ("nearest", "bilinear")
    materializations: tuple[str, ...] = ("surface", "encoded")
    diagnostics: bool = True

    def __post_init__(self):
        for name, choices in (
            ("resampling", {"nearest", "bilinear"}),
            ("materializations", {"surface", "encoded"}),
        ):
            values = getattr(self, name)
            if type(values) is not tuple or any(type(v) is not str for v in values):
                raise TypeError(f"{name} requires a tuple of strings")
            if (
                not values
                or len(set(values)) != len(values)
                or not set(values) <= choices
            ):
                raise ValueError(f"Invalid {name}")
        if "surface" not in self.materializations:
            raise ValueError("Surface materialization is required")
        if type(self.diagnostics) is not bool:
            raise TypeError("diagnostics requires bool")

    @classmethod
    def from_receipt(cls, receipt):
        value = receipt["output_demand"]
        return cls(
            tuple(value["resampling"]),
            tuple(value["materializations"]),
            value["diagnostics"],
        )


DEFAULT_OUTPUT_DEMAND = OutputDemand()


def product_fields(demand, receipt):
    """Required raw product arrays from demand and the per-band receipt.

    Export-only physical nodes and supplied visibility are adapter-owned.
    """
    fields = {"surface", "status", "validity"}
    if "encoded" in demand.materializations:
        fields.add("encoded")
    if demand.diagnostics:
        fields.update(
            (
                "toa",
                "source_toa",
                "solar_zenith",
                "relative_azimuth",
                "grid_solar_azimuth",
                "elevation_m",
                "elevation_km",
            )
        )
        if receipt["source_solar"] == "l1b-erfa-epv00-c2t06a":
            fields.add("solar_vectors")
        if receipt["ordering"] == "source-first":
            fields.update(
                ("coefficient_path", "coefficient_transmission", "coefficient_albedo")
            )
    return fields


def validate_demand(demand, correction, ordering):
    if type(demand) is not OutputDemand:
        raise TypeError("output_demand requires OutputDemand")
    if correction not in ("flat", "terrain", "adjacency", "sequential", "weak-brdf"):
        raise ValueError("Unknown correction")
    if ordering not in ("ortho-first", "source-first") or (
        ordering == "source-first" and correction not in ("flat", "terrain")
    ):
        raise ValueError("Source-first supports flat/terrain correction only")


def demand_arguments(parser):
    parser.add_argument("--resampling", nargs="+", default=("nearest", "bilinear"))
    parser.add_argument("--materialize", nargs="+", default=("surface", "encoded"))
    parser.add_argument(
        "--diagnostics", action=argparse.BooleanOptionalAction, default=True
    )


def operations():
    return {
        "lut_uploads": [],
        "lut_uses": [],
        "toa_warp_modes": [],
        "surface_warp_modes": [],
        "surface_warps": [],
    }


def materialize(c, plane, *, output_demand, stream, geometry, operation):
    result = {k: plane[k] for k in ("surface", "status", "validity")}
    if "encoded" in output_demand.materializations:
        operation.keep(plane)
        encoded = operation.empty(plane["surface"].shape, cp.uint16)
        result["encoded"] = encode_l2a(plane["surface"], out=encoded, stream=stream.ptr)
    if output_demand.diagnostics:
        result.update(plane)
        g = geometry.for_band(c["calibration"]["band"])
        result.update(
            solar_zenith=g.solar_zenith,
            relative_azimuth=g.relative_azimuth,
            grid_solar_azimuth=g.grid_solar_azimuth,
            elevation_m=g.elevation_m,
            elevation_km=g.elevation_km,
        )
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(*extra):
    return {
        name: sha(Path(__file__).with_name(name))
        for name in (
            "run.py",
            "granule.py",
            "operation.py",
            "prepare.py",
            "geometry.py",
            "reference_geometry.py",
            "check.py",
            "prepared_tables.py",
            "resource_identity.py",
            "file_runner.py",
            "lut_resources.py",
            *extra,
        )
    }


def prepare_lut(c, shape, *, visibility, stream, geometry, observed, lut_resources, operation):
    """Return provenance and fresh fields; release the table borrow after sampling."""
    coordinates = operation.keep(geometry.coordinates(c["calibration"]["band"]))
    coordinates["visibility_km"] = visibility
    borrow = lut_resources.borrow(c, observed=observed)
    lut = operation.enter_context(borrow)
    terms = lut.sample(
        **coordinates,
        out=tuple(operation.empty(shape, cp.float32) for _ in range(6)),
        stream=stream.ptr,
    )
    provenance = lut.provenance
    operation.release(borrow)
    return provenance, terms, coordinates


def _finalize_correction(plane, surface, stream, operation):
    """Own final masks for fresh Float32 correction output on the caller stream.

    Prior nonzero status wins; prior invalid bits or nonfinite correction get
    SourceNodata. Invalid output becomes NaN. Input masks/TOA stay unchanged.
    All pixel work stays on CUDA.
    """
    operation.keep((plane, surface))
    with stream:
        prior = operation.keep(cp.unpackbits(plane["validity"], bitorder="little"))
        prior = prior[:surface.size].reshape(surface.shape)
        success = operation.keep(plane["status"] == cp.uint8(PixelStatus.VALID))
        prior_valid = operation.keep(prior != 0)
        accepted = operation.keep(prior_valid & success)
        finite = operation.keep(cp.isfinite(surface))
        valid = operation.keep(accepted & finite)
        invalid = operation.keep(~valid)
        rejected = operation.keep(success & invalid)
        status = operation.keep(cp.where(
            rejected, cp.uint8(PixelStatus.SOURCE_NODATA), plane["status"]
        ))
        cp.copyto(surface, cp.float32("nan"), where=invalid)
        validity = operation.keep(cp.packbits(valid, bitorder="little"))
        tail = surface.size % 8
        if tail:
            padding = operation.keep(plane["validity"][-1] & cp.uint8(0xff ^ ((1 << tail) - 1)))
            validity[-1] |= padding
    return {**plane, "surface": surface, "status": status, "validity": validity}


def correct_planes(
    c,
    planes,
    *,
    visibility,
    correction,
    stream,
    geometry,
    output_demand,
    observed,
    lut_resources,
    operation,
):
    """Apply the selected correction to co-registered resident TOA planes."""
    operation.keep((planes, visibility, geometry, lut_resources))
    shape = (c["destination"]["height"], c["destination"]["width"])
    provenance, terms, coordinates = prepare_lut(
        c,
        shape,
        visibility=visibility,
        stream=stream,
        geometry=geometry,
        observed=observed,
        lut_resources=lut_resources,
        operation=operation,
    )
    irradiance = c["calibration"]["solar_irradiance"]
    if correction == "flat":
        coefficients = terms.coefficients(
            irradiance,
            coordinates["solar_zenith_deg"],
            out=tuple(operation.empty(shape, cp.float32) for _ in range(3)),
            stream=stream.ptr,
        )
    else:
        cosine, sky = operation.keep(geometry.terrain(c["calibration"]["band"]))
        workspace = operation.empty((1, correction_workspace_bytes(shape)), cp.uint8)
    results = {}
    for mode, plane in planes.items():
        toa = plane["toa"]
        if correction == "flat":
            surface = toa_to_surface(
                toa, coefficients, out=operation.empty(shape, cp.float32), stream=stream.ptr
            )
        else:
            surface = correct_surface(
                toa,
                terms,
                coordinates["solar_zenith_deg"],
                cosine,
                sky,
                solar_irradiance=irradiance,
                pixel_size_m=c["destination"]["transform"][1],
                correction=correction,
                workspace=workspace,
                out=operation.empty(shape, cp.float32),
                stream=stream.ptr,
            )
        results[mode] = materialize(
            c,
            _finalize_correction(plane, surface, stream, operation),
            output_demand=output_demand,
            stream=stream,
            geometry=geometry,
            operation=operation,
        )
    return results, provenance


def coefficient_maps(
    c, toa, *, visibility, correction, stream, geometry, observed, lut_resources, operation
):
    operation.keep((toa, visibility, geometry, lut_resources))
    shape = toa.shape
    _lut, terms, coordinates = prepare_lut(
        c,
        shape,
        visibility=visibility,
        stream=stream,
        geometry=geometry,
        observed=observed,
        lut_resources=lut_resources,
        operation=operation,
    )
    out = tuple(operation.empty(shape, cp.float32) for _ in range(3))
    if correction == "flat":
        return terms.coefficients(
            c["calibration"]["solar_irradiance"],
            coordinates["solar_zenith_deg"],
            out=out,
            stream=stream.ptr,
        )
    if correction != "terrain":
        raise ValueError(
            "Source-first correction supports flat or terrain coefficient maps"
        )
    cosine, sky = operation.keep(geometry.terrain(c["calibration"]["band"]))
    return terrain_coefficients(
        toa,
        terms,
        coordinates["solar_zenith_deg"],
        cosine,
        sky,
        solar_irradiance=c["calibration"]["solar_irradiance"],
        pixel_size_m=c["destination"]["transform"][1],
        workspace=operation.empty((1, correction_workspace_bytes(shape)), cp.uint8),
        out=out,
        stream=stream.ptr,
    )


def source_first_correct(
    c,
    plane,
    grid,
    *,
    mode,
    visibility,
    correction,
    stream,
    geometry,
    warp,
    prepared,
    output_demand,
    observed,
    lut_resources,
    operation,
):
    parent = operation
    with parent.enter_context(_Operation(stream)) as operation:
        operation.keep((plane, grid, geometry, warp, prepared, visibility, lut_resources))
        coefficients = coefficient_maps(
            c,
            plane["toa"],
            visibility=visibility,
            correction=correction,
            stream=stream,
            geometry=geometry,
            observed=observed,
            lut_resources=lut_resources,
            operation=operation,
        )
        registered = grid.registered_grid(
            grid.granules[0].granule_id, source_shape=tuple(c["source_shape"])
        )
        common = (
            coefficients.path_reflectance,
            coefficients.transmission,
            coefficients.spherical_albedo,
        )
        source_fields = operation.keep(geometry.source_coefficients(registered, common))
        source = plane["source_toa"]
        surface = toa_to_surface(
            source,
            AtmosphericCoefficients(
                coefficients.band, *source_fields, coefficients.provenance + ":source-grid"
            ),
            out=operation.empty(source.shape, cp.float32),
            stream=stream.ptr,
        )
        d = c["destination"]
        destination = Destination(d["width"], d["height"], tuple(d["transform"]), d["crs"])
        result = warp.warp_geolocation(
            surface,
            prepared,
            destination=destination,
            resampling=(mode,),
            source_nodata=float("nan"),
            fill=float("nan"),
        )
        operation.completed()
    operation = parent
    observed["surface_warp_modes"].append(list(result.planes))
    observed["surface_warps"].append(result.receipt)
    final = result.planes[mode]
    plane = {
        **plane,
        "surface": final.pixels,
        "status": final.status,
        "validity": final.validity,
    }
    if output_demand.diagnostics:
        plane.update(
            coefficient_path=common[0],
            coefficient_transmission=common[1],
            coefficient_albedo=common[2],
        )
    return materialize(
        c,
        plane,
        output_demand=output_demand,
        stream=stream,
        geometry=geometry,
        operation=operation,
    )


def validate_band_inputs(configuration, source, quality):
    """Check decoded CuPy storage before creating processing resources.

    UInt16 source is HW; UInt8 quality is CHW with nine components. Positive
    quality strides permit interleaved backing storage. Arrays stay caller-owned,
    unmodified and ready on the explicit processing stream until completion.
    """
    shape = tuple(configuration["source_shape"])
    for name, array, dtype, expected in (
        ("source", source, cp.uint16, shape),
        ("quality", quality, cp.uint8, (9, *shape)),
    ):
        if not isinstance(array, cp.ndarray):
            raise TypeError(f"{name} requires a decoded CuPy array")
        if array.dtype != dtype or array.shape != expected:
            raise ValueError(f"{name} requires {dtype} with shape {expected}")
        if array.device.id != cp.cuda.Device().id:
            raise ValueError(f"{name} must reside on the processing device")
        if any(stride <= 0 for stride in array.strides):
            raise ValueError(f"{name} requires positive strides")


def stage_toa(
    configuration,
    *,
    source,
    quality,
    stream,
    geometry,
    granule_session,
    prepared_grids,
    operation,
    grid_step,
    output_demand=DEFAULT_OUTPUT_DEMAND,
    lut_resources=None,
    input_resources=None,
):
    """Return (planes, grid, prepared, receipt) for caller-owned band staging.

    source is caller-owned UInt16 HW; quality is UInt8 CHW with nine components.
    Both reside on the current device and are ready on stream. Keep their storage
    alive and unmodified through stream completion, including failure drainage.
    This function performs no imagery I/O.
    Planes/grid own their CuPy buffers. prepared_grids owns the prepared snapshot
    through final warps and closes before the warp session. The parent operation
    drains before releasing either owner on failure. Staging scratch is retained
    until the blocking TOA warp completes. Modes
    follow output_demand; no LUT correction or encoding runs during staging.
    Provisional TOA remains a prerequisite of terrain coefficients and DDV.
    """
    validate_demand(output_demand, "flat", "ortho-first")
    granule_session.validate(configuration, stream=stream, grid_step=grid_step)
    validate_band_inputs(configuration, source, quality)
    c = configuration
    input_resources = checked_inputs(c, input_resources)
    if lut_resources is not None:
        lut_resources.verify(c)
    model, warp = granule_session.model, granule_session.warp
    granule, detector = granule_session.granule, granule_session.detector
    band = c["calibration"]["band"]
    destination = Destination(
        **{**c["destination"], "transform": tuple(c["destination"]["transform"])}
    )
    tick = time.monotonic()
    with stream, operation.enter_context(_Operation(stream)) as operation:
        operation.keep((geometry, granule_session, lut_resources))
        grid = operation.keep(model.compute(band, detector))
        source_shape = tuple(granule.size(band_info(band).resolution))
        if source_shape != tuple(c["source_shape"]):
            raise ValueError("Source dimensions differ from native metadata")
        registered = grid.registered_grid(
            grid.granules[0].granule_id, source_shape=source_shape
        )
        physical_resources = input_resources.physical_receipt(model.resource_paths())
        physical_report = model.report()
        if physical_report["uncertified_nodes"]:
            raise ValueError("Physical nodes contain unresolved terrain intersections")
        validity = quality_validity(
            tuple(quality[i] for i in range(9)),
            out=operation.empty(source_shape, cp.uint8),
            stream=stream.ptr,
        )
        solar_vectors = None
        source_solar = c["geometry"].get("source_solar", "l1b")
        if source_solar not in ("l1b", "l1c"):
            raise ValueError("Source solar policy must be l1b or l1c")
        if source_solar == "l1b" and c["geometry"].get("solar", "spatial") != "mean":
            sun_vectors = operation.keep(granule_session.solar_vectors(band))
            solar_vectors = operation.keep(cp.asarray(sun_vectors))
            illumination = source_illumination(
                *grid.values,
                tuple(solar_vectors[:, i : i + 1] for i in range(3)),
                offset=registered.offset,
                step=registered.step,
                convention=registered.convention,
                out=operation.empty(source_shape, cp.float32),
                workspace=operation.empty(
                    (1, source_illumination_workspace_bytes(grid.shape)), cp.uint8
                ),
                stream=stream,
            )
        else:
            illumination = operation.keep(geometry.source_illumination(registered, band))
        source_toa = operation.empty(source_shape, cp.float32)
        l1b_to_reflectance(
            source,
            BandCalibration(**c["calibration"]),
            illumination,
            validity=validity,
            out=source_toa,
            stream=stream.ptr,
        )
        prepared = prepared_grids.enter_context(warp.prepare_grid(registered))
        ortho = warp.warp_geolocation(
            source_toa,
            prepared,
            destination=destination,
            resampling=output_demand.resampling,
            source_nodata=float("nan"),
            fill=float("nan"),
        )
        operation.completed()
        planes = {
            mode: {
                "toa": plane.pixels,
                "source_toa": source_toa,
                "status": plane.status,
                "validity": plane.validity,
            }
            for mode, plane in ortho.planes.items()
        }
        if solar_vectors is not None:
            for plane in planes.values():
                plane["solar_vectors"] = solar_vectors
        receipt = {
            "physical": physical_report,
            "physical_report_scope": "granule cumulative",
            "resources": physical_resources,
            "warp": ortho.receipt,
            "calibration": "source grid before resampling",
            "source_solar": "l1b-erfa-epv00-c2t06a"
            if solar_vectors is not None
            else "l1c-grid-or-mean",
            "solar_timing": {
                "sampling": granule_session.solar_sampling,
                "reference": granule_session.receipt.get("solar_sampling"),
                "first_row": grid.first_row,
                "line_offset": grid.line_offset,
                "step": grid.step,
            }
            if solar_vectors is not None
            else None,
            "spatial_geometry": dict(geometry.receipt),
            "explicit_field_h2d_bytes": 0,
            "field_h2d_bytes": {},
            "stream": stream.ptr,
            "context": cp.cuda.driver.ctxGetCurrent(),
            "processing_seconds": time.monotonic() - tick,
            "registration": {
                "offset": list(registered.offset),
                "step": list(registered.step),
                "convention": registered.convention,
            },
            "grid_shape": list(grid.shape),
        }
    return planes, grid, prepared, receipt


def run(
    configuration,
    *,
    source,
    quality,
    stream,
    session_library,
    inverse_library,
    helper_library,
    grid_step,
    correction="flat",
    geometry=None,
    ordering="ortho-first",
    granule_session=None,
    output_demand=DEFAULT_OUTPUT_DEMAND,
    lut_resources=None,
    input_resources=None,
    physical_resources=None,
    surface_resources=None,
):
    """Return completed owned selected surfaces/masks, physical grid and receipt.

    source and quality follow stage_toa() ownership, layout and stream rules.
    Success completes the supplied stream; failures drain submitted processing
    before releasing local arrays. Imagery I/O belongs to the caller.
    OutputDemand is validated before resource creation. Defaults retain both
    filters, physical Float32 surfaces, encoded UInt16 and auxiliary diagnostics.
    Source-first prepares coefficients from provisional TOA and corrects source
    TOA before its final warp; it performs no discarded destination correction.
    Native errors retain their codes. Returned arrays survive owner closure.
    A caller-supplied input_resources owner supplies validated immutable file
    identities. Workload declaration/admission policy belongs to the caller.
    Imagery checksums are staging-owned provenance.
    """
    validate_demand(output_demand, correction, ordering)
    validate_band_inputs(configuration, source, quality)
    tick = time.monotonic()
    c = configuration
    input_resources = checked_inputs(c, input_resources)
    owns_geometry, owns_physical = geometry is None, granule_session is None
    observed = operations()
    owns_tables = lut_resources is None
    with stream, _Operation(stream) as operation:
        if owns_tables:
            tables = operation.enter_context(PreparedSen2CorTables(stream=stream))
            lut_resources = LutResources(tables)
        lut_resources.validate_stream(stream)
        tables_before = lut_resources.tables.receipt()
        if owns_tables:
            lut_resources.register((c,))
        else:
            lut_resources.verify(c)
        if granule_session is None:
            granule_session = operation.enter_context(
                GranuleSession(
                    (c,),
                    stream=stream,
                    session_library=session_library,
                    inverse_library=inverse_library,
                    helper_library=helper_library,
                    grid_step=grid_step,
                    physical_resources=physical_resources,
                )
            )
        granule_session.validate(c, stream=stream, grid_step=grid_step)
        if geometry is None:
            geometry = operation.enter_context(
                NativeGeometry(
                    c,
                    stream=stream,
                    detector=granule_session.detector,
                    input_resources=input_resources,
                    surface_resources=surface_resources,
                )
            )

        operation.keep((geometry, granule_session, lut_resources))
        grids = operation.enter_context(_Operation(stream))
        staged, grid, prepared, receipt = stage_toa(
            c,
            source=source,
            quality=quality,
            stream=stream,
            geometry=geometry,
            granule_session=granule_session,
            prepared_grids=grids,
            lut_resources=lut_resources,
            operation=operation,
            input_resources=input_resources,
            grid_step=grid_step,
            output_demand=output_demand,
        )
        operation.keep((staged, grid))
        if ordering != "source-first":
            grids.close()
        if owns_physical:
            granule_session.close_physical()
            if ordering != "source-first":
                granule_session.close()
        observed["toa_warp_modes"].append(list(staged))
        visibility = operation.keep(cp.full((1, 1), c["visibility_km"], cp.float32))
        if ordering == "source-first":
            results = {
                mode: source_first_correct(
                    c,
                    plane,
                    grid,
                    mode=mode,
                    visibility=visibility,
                    correction=correction,
                    stream=stream,
                    geometry=geometry,
                    warp=granule_session.warp,
                    prepared=prepared,
                    output_demand=output_demand,
                    observed=observed,
                    lut_resources=lut_resources,
                    operation=operation,
                )
                for mode, plane in staged.items()
            }
        else:
            results, _ = correct_planes(
                c,
                staged,
                visibility=visibility,
                correction=correction,
                stream=stream,
                geometry=geometry,
                output_demand=output_demand,
                observed=observed,
                lut_resources=lut_resources,
                operation=operation,
            )
        grids.close()
        stream.synchronize()
        operation.completed()
        receipt.update(
            physical_preparation_owned=owns_physical,
            geometry_preparation_owned=owns_geometry,
            correction=correction,
            ordering=ordering,
            output_demand=asdict(output_demand),
            operations=observed,
            spatial_geometry=dict(geometry.receipt),
            explicit_lut_h2d_bytes=sum(v["bytes"] for v in observed["lut_uploads"]),
            lut=observed["lut_uses"][0]["provenance"],
            prepared_tables=lut_resources.receipt(tables_before),
            processing_seconds=time.monotonic() - tick,
            boundary=(
                "Caller-decoded device inputs, physical setup/calibration, required "
                "TOA/coefficients and selected final materializations to resident completion; "
                "input decoding and exports are outside"
            ),
        )
    if owns_tables:
        receipt["prepared_tables"]["closed"] = lut_resources.tables.receipt()
    return results, grid, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--session-library", type=Path, required=True)
    p.add_argument("--inverse-library", type=Path, required=True)
    p.add_argument("--helper-library", type=Path, required=True)
    p.add_argument("--grid-step", type=float, default=64.0)
    p.add_argument(
        "--correction",
        choices=("flat", "terrain", "adjacency", "sequential", "weak-brdf"),
        default="sequential",
    )
    p.add_argument(
        "--ordering", choices=("ortho-first", "source-first"), default="ortho-first"
    )
    p.add_argument("--output", type=Path, required=True)
    demand_arguments(p)
    a = p.parse_args()
    demand = OutputDemand(tuple(a.resampling), tuple(a.materialize), a.diagnostics)
    validate_demand(demand, a.correction, a.ordering)
    if a.output.exists() or not np.isfinite(a.grid_step) or a.grid_step <= 0:
        raise ValueError("Fresh output and positive finite grid step required")
    if not json.loads(os.environ.get("CUGEO_GPU_HELD", "[]")):
        raise RuntimeError("Run through cugeo-geometry/tools/gpu_run")
    if any(
        importlib.util.find_spec(name) is not None for name in ("osgeo", "rasterio")
    ):
        raise RuntimeError("Use an isolated runtime without reference engines")
    os.environ["CUGEO_RASTER_LIBRARY"] = str(a.session_library.resolve())
    c = json.loads(a.input.read_text())
    stream = cp.cuda.Stream(non_blocking=True)
    from file_runner import read_band

    tick = time.monotonic()
    with read_band(c, stream=stream) as (source, quality, reads):
        results, grid, receipt = run(
            c,
            source=source,
            quality=quality,
            stream=stream,
            session_library=a.session_library,
            inverse_library=a.inverse_library,
            helper_library=a.helper_library,
            grid_step=a.grid_step,
            correction=a.correction,
            ordering=a.ordering,
            output_demand=demand,
        )
    receipt.update(reads)
    receipt["file_processing_seconds"] = time.monotonic() - tick
    a.output.mkdir(parents=True)
    with stream:
        if demand.diagnostics:
            nodes = grid.values.get(stream=stream)
            np.save(a.output / "fresh-physical-nodes.npy", nodes, allow_pickle=False)
        for mode, planes in results.items():
            for name, array in planes.items():
                values = array.get(stream=stream)
                np.save(a.output / f"{mode}-{name}.npy", values, allow_pickle=False)
            finite = int(np.isfinite(np.load(a.output / f"{mode}-surface.npy")).sum())
            if not finite:
                raise ValueError("Pipeline compared no finite surface pixels")
            receipt[mode] = {
                "finite_surface_pixels": finite,
                "total_pixels": int(planes["surface"].size),
            }
    registered = grid.registered_grid(
        grid.granules[0].granule_id, source_shape=tuple(c["source_shape"])
    )
    receipt.update(
        registration={
            "offset": list(registered.offset),
            "step": list(registered.step),
            "convention": registered.convention,
        },
        input=c,
        input_sha256=sha(a.input),
        all_physical_nodes_fresh=True,
        runtime_reference_imports=[
            name for name in sys.modules if name.split(".")[0] in ("osgeo", "rasterio")
        ],
        source_sha256=source_hashes(),
        libraries={
            str(path.resolve()): sha(path)
            for path in (a.session_library, a.inverse_library, a.helper_library)
        },
        physical_libraries={
            name: {"path": os.environ[name], "sha256": sha(os.environ[name])}
            for name in (
                "CUGEO_PHYSICAL_MODEL_LIBRARY",
                "CUGEO_PHYSICAL_TERRAIN_LIBRARY",
            )
        },
    )
    (a.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {key: receipt[key] for key in (*demand.resampling, "processing_seconds")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
