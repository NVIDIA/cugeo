# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native geometry orchestration; no pixel calculations or reference imports."""

import os
import operator
from dataclasses import replace
from pathlib import Path

import cupy as cp
from adjacent_geometry import (
    compose_fields,
    compose_selected_fields,
    configurations,
    native_selection_invariant,
)
from affine import Affine
from cugeo.raster._ffi.lifecycle import _close_resources
from cugeo.raster.extensions.sentinel2._surface_geometry import _SurfaceGeometryComposition
from cugeo.raster.io.sentinel2 import Sentinel2Product
from cugeo.raster.extensions.sentinel2.surface_reflectance import (
    SurfaceFieldSampler,
    SurfaceGeometryFields,
    SurfaceGeometryPlan,
    terrain_illumination,
)
from resource_identity import checked_inputs

BANDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)


def fields(shape):
    return SurfaceGeometryFields(*(cp.empty(shape, cp.float32) for _ in range(6)))


class _TileGeometry:
    def __init__(
        self,
        configuration,
        *,
        stream,
        source_window_shape=(256, 1024),
        input_resources=None,
        surface_resources=None,
    ):
        self.stream = stream
        self._input_resources = checked_inputs(configuration, input_resources)
        self._surface_resources = surface_resources
        self._owners = []
        self._closed = False
        self._field_sampler = None
        try:
            with stream:
                self._initialize(configuration, source_window_shape)
        except BaseException as error:
            _close_resources((self,), error)
            raise

    def _initialize(self, configuration, source_window_shape):
        c = configuration
        stream = self.stream
        d = c["destination"]
        self.shape = (d["height"], d["width"])
        self.halo_shape = (d["height"] + 2, d["width"] + 2)
        t = list(d["transform"])
        t[0] -= t[1]
        t[3] -= t[5]
        self.policy = c["geometry"]
        self._nodal = self.policy.get("viewing", "mean") == "nodal"
        self._view_pairs = {}
        expected_resources = self.policy["resource_sha256"]
        with Sentinel2Product(c["l1c"]) as product:
            self.plan = self._own(
                SurfaceGeometryPlan(
                    product,
                    shape=self.halo_shape,
                    transform=Affine.from_gdal(*t),
                    epsg=int(d["crs"].split(":")[1]),
                    dem=c["paths"]["dem"],
                    hgt_cells=self.policy["hgt_cells"],
                    interpolation=self.policy.get("dem_interpolation", "bilinear"),
                    viewing=self.policy.get("viewing", "mean"),
                    detector=self.policy.get("detector") if self._nodal else None,
                    mean_solar_angles=(c["solar_zenith_deg"], c["solar_azimuth_deg"])
                    if self.policy.get("solar", "spatial") == "mean"
                    else None,
                    _dem_resource=None
                    if self._surface_resources is None
                    else self._surface_resources.dem,
                )
            )
        if set(self.plan.resources) != set(expected_resources):
            raise ValueError("Geometry resource inventory differs from declared identities")
        self.source_window_shape = tuple(int(v) for v in source_window_shape)
        if len(self.source_window_shape) != 2 or min(self.source_window_shape) <= 0:
            raise ValueError("Source window shape must have two positive extents")
        window_capacity = self.source_window_shape[0] * self.source_window_shape[1]
        self.source_window_capacity = window_capacity
        maximum_rows = max(window_capacity, self.halo_shape[0] * self.halo_shape[1])
        scratch_bytes = max(
            SurfaceGeometryPlan.workspace_bytes(self.halo_shape),
            SurfaceGeometryPlan.illumination_workspace_bytes(self.source_window_shape),
            SurfaceFieldSampler.workspace_bytes(self.source_window_shape),
        )
        self.prepared = self._own(
            self.plan.prepare(
                maximum_rows=maximum_rows,
                stream=stream,
                _dem_upload=None
                if self._surface_resources is None
                else self._surface_resources.upload,
            )
        )
        self.scratch = cp.empty((1, scratch_bytes), cp.uint8)
        self.halo = fields(self.halo_shape)
        self.prepared.execute(out=self.halo, workspace=self.scratch, band="B04", stream=stream)
        if self.policy.get("constant_altitude_m") is not None:
            self.halo.elevation_m.fill(self.policy["constant_altitude_m"])
            self.halo.elevation_km.fill(self.policy["constant_altitude_m"] / 1000)
        self._bands = {"B04": self._crop(self.halo)}
        self._terrain = {}
        self.spacing = (d["transform"][1], -d["transform"][5])
        self.receipt = {
            "source_window_shape": self.source_window_shape,
            "source_window_capacity": window_capacity,
            "prepared_maximum_rows": maximum_rows,
            "scratch_bytes": self.scratch.nbytes,
            "source_illumination": {},
            "staging_bytes": self.plan.staging_bytes,
            "dem_upload_reused": self._surface_resources is not None,
            "dem_upload_shared_bytes": 0
            if self._surface_resources is None
            else self._surface_resources.upload.nbytes,
            "geometry_field_h2d_bytes": 0,
            "terrain_illumination_preparations": 0,
            "height_datum": "EGM96 orthometric metres",
            "dem_interpolation": self.plan.interpolation,
            "solar_policy": self.policy.get("solar", "spatial"),
            "viewing_policy": "per-band detector nodes" if self._nodal else "per-band L1C means",
            "viewing_detector": self.plan.detector,
            "convergence": "runtime-profile PROJ WGS84 UTM",
            "destination_halo_pixels": 1,
            "constant_altitude_m": self.policy.get("constant_altitude_m"),
            "safe": str(Path(c["l1c"]).resolve()),
            "resources": expected_resources,
            "hgt_cells": self.policy["hgt_cells"],
        }
        projector = Path(os.environ["CUGEO_PROJ_LIBRARY"]).resolve()
        self.receipt["projector"] = {
            "path": str(projector),
            "sha256": self._input_resources.identity(projector),
        }
        self.configuration = c

    @staticmethod
    def _crop(value):
        return SurfaceGeometryFields(*(v[1:-1, 1:-1] for v in value._arrays()))

    def for_band(self, band):
        if band not in self._bands:
            relative = cp.empty(self.shape, cp.float32)
            self.prepared.relative_azimuth(
                out=relative,
                workspace=self.scratch,
                band=band,
                origin=(1, 1),
                stream=self.stream,
            )
            self._bands[band] = replace(self._bands["B04"], relative_azimuth=relative)
        return self._bands[band]

    def source_illumination(self, registered, band):
        if self.policy.get("solar", "spatial") == "mean":
            return cp.full((1, 1), self.configuration["illumination"], cp.float32)
        output = cp.empty(registered.source_shape, cp.float32)
        windows = 0
        maximum_pixels = 0
        for origin, region in self._source_windows(registered.source_shape):
            window = output[region]
            self.prepared.sample_registered_illumination(
                registered.longitude,
                registered.latitude,
                offset=registered.offset,
                step=registered.step,
                convention=registered.convention,
                origin=origin,
                out=window,
                workspace=self.scratch,
                stream=self.stream,
            )
            windows += 1
            maximum_pixels = max(maximum_pixels, window.size)
        self.receipt["source_illumination"][band] = {
            "shape": output.shape,
            "output_bytes": output.nbytes,
            "windows": windows,
            "maximum_window_pixels": maximum_pixels,
        }
        return output

    def _view_pair(self, band):
        if band not in self._view_pairs:
            pair = tuple(cp.empty(self.halo_shape, cp.float32) for _ in range(2))
            self.prepared.viewing(out=pair, workspace=self.scratch, band=band, stream=self.stream)
            self._view_pairs[band] = pair
        return self._view_pairs[band]

    def _source_windows(self, shape):
        height, width = shape
        rows, columns = self.source_window_shape
        for y in range(0, height, rows):
            for x in range(0, width, columns):
                yield (x, y), (slice(y, y + rows), slice(x, x + columns))

    def source_coefficients(self, registered, coefficients):
        if self._field_sampler is None:
            d = self.configuration["destination"]
            self._field_sampler = self._own(
                SurfaceFieldSampler(
                    shape=self.shape,
                    transform=Affine.from_gdal(*d["transform"]),
                    epsg=int(d["crs"].split(":")[1]),
                    maximum_rows=self.source_window_capacity,
                )
            )
        output = tuple(cp.empty(registered.source_shape, cp.float32) for _ in range(3))
        for origin, region in self._source_windows(registered.source_shape):
            self._field_sampler.sample(
                registered.longitude,
                registered.latitude,
                coefficients,
                offset=registered.offset,
                step=registered.step,
                convention=registered.convention,
                origin=origin,
                out=tuple(v[region] for v in output),
                workspace=self.scratch,
                stream=self.stream,
            )
        return output

    def coordinates(self, band):
        g = self.for_band(band)
        return {
            "solar_zenith_deg": g.solar_zenith,
            "relative_azimuth_deg": g.relative_azimuth,
            "view_zenith_deg": cp.full(
                (1, 1), self.plan.viewing_zenith[BANDS.index(band)], cp.float32
            ),
            "elevation_km": g.elevation_km,
        }

    def terrain(self, band):
        halo = self._halo_for_band(band)
        policy = self.policy.get("gradient", "central")
        key = (id(halo.elevation_m), id(halo.solar_zenith), id(halo.grid_solar_azimuth), policy)
        if key not in self._terrain:
            solar = halo.solar_zenith
            azimuth = halo.grid_solar_azimuth
            cosine, sky = terrain_illumination(
                halo.elevation_m,
                solar,
                azimuth,
                pixel_spacing_m=self.spacing,
                gradient=policy,
                out=(
                    cp.empty(self.halo_shape, cp.float32),
                    cp.empty(self.halo_shape, cp.float32),
                ),
                stream=self.stream.ptr,
            )
            self._terrain[key] = (cosine[1:-1, 1:-1], sky[1:-1, 1:-1])
            self.receipt["terrain_illumination_preparations"] = len(self._terrain)
        return self._terrain[key]

    def _halo_for_band(self, band):
        return self.halo

    def _own(self, owner):
        self._owners.append(owner)
        return owner

    def close(self):
        """Drain, then close in reverse acquisition order; retain failed owners for retry."""
        if not self._closed:
            self.stream.synchronize()
            while self._owners:
                self._owners[-1].close()
                self._owners.pop()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        _close_resources((self,), error)


class NativeGeometry(_TileGeometry):
    """Compose explicit official L1C products in primary, then neighbor order.

    Each product retains its registration. Destination/halo samples select one
    complete field set, including band viewing geometry. Source calibration
    selects only the first finite illumination. Destination/halo samples without
    a complete field set remain NaN with selected product index -1.
    Composition and closure use the supplied stream;
    returned arrays retain their storage after closure. Callers must not modify
    shared geometry arrays or native-plan metadata while this owner is in use.
    input_resources and surface_resources are retained and shared across all
    products, including the explicit orthometric DEM/upload pair. Native plans,
    scratch and composed outputs belong to each NativeGeometry independently.
    """

    def __init__(
        self,
        configuration,
        *,
        stream,
        source_window_shape=(256, 1024),
        detector=None,
        input_resources=None,
        surface_resources=None,
    ):
        if configuration["geometry"].get("viewing", "mean") == "nodal" and detector is not None:
            if isinstance(detector, bool):
                raise ValueError("Viewing detector must be a physical detector ID")
            detector = int(detector) if isinstance(detector, str) and detector.isdecimal() else operator.index(detector)
            declared = configuration["geometry"].get("detector")
            if declared is not None and declared != detector:
                raise ValueError("Viewing detector differs from the parsed source detector")
            configuration = dict(configuration, geometry=dict(configuration["geometry"], detector=detector))
        input_resources = checked_inputs(configuration, input_resources)
        tiles = configurations(configuration)
        super().__init__(
            tiles[0],
            stream=stream,
            source_window_shape=source_window_shape,
            input_resources=input_resources,
            surface_resources=surface_resources,
        )
        self._neighbors = []
        self._halos = {}
        self._viewing = {}
        self._primary_halo = self.halo
        try:
            with stream:
                for child in tiles[1:]:
                    self._neighbors.append(
                        self._own(
                            _TileGeometry(
                                child,
                                stream=stream,
                                source_window_shape=source_window_shape,
                                input_resources=input_resources,
                                surface_resources=surface_resources,
                            )
                        )
                    )
                if self._neighbors or self._nodal:
                    self._bands = {}
                    self.halo = self._halo_for_band("B04")
                    self.receipt["resources"] = configuration["geometry"]["resource_sha256"]
                    self.receipt["staging_bytes"] += sum(
                        tile.plan.staging_bytes for tile in self._neighbors
                    )
                    self.receipt["supplemental_geometry"] = [
                        tile.receipt for tile in self._neighbors
                    ]
                    self.receipt["overlap_policy"] = "first complete geometry in declared order"
        except BaseException as error:
            _close_resources((self,), error)
            raise

    def _halo_for_band(self, band):
        if not self._neighbors and not self._nodal:
            return self.halo
        if band not in self._halos:
            with self.stream:
                tiles = (self, *self._neighbors)
                common = [
                    self._primary_halo._arrays(),
                    *(tile.halo._arrays() for tile in self._neighbors),
                ]
                band_id = BANDS.index(band)
                viewing = [tile._view_pair(band)[0] if self._nodal else tile.plan.viewing_zenith[band_id] for tile in tiles]
                reference = None if band == "B04" else (self.halo._arrays(), self._selection)
                if not self._nodal and reference is not None and native_selection_invariant(
                    [(tile.plan.viewing_zenith[3], tile.plan.viewing_azimuth[3]) for tile in tiles],
                    [
                        (z, tile.plan.viewing_azimuth[band_id])
                        for z, tile in zip(viewing, tiles, strict=True)
                    ],
                ):
                    output, viewing = compose_selected_fields(
                        reference[0],
                        self._selection,
                        self._relative_halos(band),
                        viewing,
                        array_module=cp,
                    )
                else:
                    output, viewing, selected = compose_fields(
                        common,
                        self._relative_halos(band),
                        viewing,
                        array_module=cp,
                        reference=reference,
                    )
                    if band == "B04":
                        self._selection = selected
                self._halos[band] = SurfaceGeometryFields(*output)
                self._viewing[band] = viewing[1:-1, 1:-1]
        return self._halos[band]

    def _relative_halos(self, band):
        if self._nodal:
            for tile in (self, *self._neighbors):
                yield tile._view_pair(band)[1]
        elif band == "B04":
            yield self._primary_halo.relative_azimuth
            for tile in self._neighbors:
                yield tile.halo.relative_azimuth
        else:
            relative = cp.empty(self.halo_shape, cp.float32)
            for tile in (self, *self._neighbors):
                tile.prepared.relative_azimuth(
                    out=relative, workspace=tile.scratch, band=band, stream=self.stream
                )
                yield relative

    def for_band(self, band):
        with self.stream:
            if not self._neighbors and not self._nodal:
                return super().for_band(band)
            if band not in self._bands:
                self._bands[band] = self._crop(self._halo_for_band(band))
            return self._bands[band]

    def coordinates(self, band):
        with self.stream:
            result = super().coordinates(band)
            if self._neighbors or self._nodal:
                result["view_zenith_deg"] = self._viewing[band]
            return result

    def terrain(self, band):
        with self.stream:
            return super().terrain(band)

    def source_coefficients(self, registered, coefficients):
        with self.stream:
            return super().source_coefficients(registered, coefficients)

    def source_illumination(self, registered, band):
        """Return source calibration illumination, independent of viewing/convergence."""
        with self.stream:
            if not self._neighbors or self.policy.get("solar", "spatial") == "mean":
                return super().source_illumination(registered, band)
            output = cp.empty(registered.source_shape, cp.float32)
            buffer = cp.empty(self.source_window_shape, cp.float32)
            windows = maximum_pixels = 0
            with _SurfaceGeometryComposition(self.stream) as composition:
                for origin, region in self._source_windows(registered.source_shape):
                    window = output[region]
                    candidate = buffer[: window.shape[0], : window.shape[1]]
                    for index, tile in enumerate((self, *self._neighbors)):
                        tile.prepared.sample_registered_illumination(
                            registered.longitude,
                            registered.latitude,
                            offset=registered.offset,
                            step=registered.step,
                            convention=registered.convention,
                            origin=origin,
                            out=candidate,
                            workspace=tile.scratch,
                            stream=self.stream,
                        )
                        composition.compose((candidate,), out=(window,), product_index=index)
                    windows += 1
                    maximum_pixels = max(maximum_pixels, window.size)
            self.receipt["source_illumination"][band] = {
                "shape": output.shape,
                "output_bytes": output.nbytes,
                "windows": windows,
                "maximum_window_pixels": maximum_pixels,
                "field_buffer_bytes": buffer.nbytes,
            }
            return output
