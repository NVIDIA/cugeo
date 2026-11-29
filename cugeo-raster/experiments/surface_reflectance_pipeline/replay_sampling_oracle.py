# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded adapters to the independent original-XDR interpolation owner.

Coordinates are observed LUT inputs, not independently expected physical truth.
Each comparison checks all six fields and their NaN masks, then returns only
small evidence. Source bytes must match the explicit manifest and live borrow.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from prepared_table_oracle import sample_raw

COORDINATES = (
    "visibility_km",
    "solar_zenith_deg",
    "elevation_km",
    "view_zenith_deg",
    "relative_azimuth_deg",
)
FIELDS = (
    "path_radiance",
    "diffuse_flux",
    "beam_flux",
    "direct_transmittance",
    "diffuse_transmittance",
    "spherical_albedo",
)


def fingerprint(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes()).hexdigest()


@dataclass(frozen=True)
class TableIdentity:
    band: str
    resolution: int
    spacecraft: str
    sha256: str

    @classmethod
    def configuration(cls, configuration, *, band=None, resolution=None):
        return cls(
            band or configuration["calibration"]["band"],
            configuration["resolution"] if resolution is None else resolution,
            configuration["spacecraft"],
            configuration["hashes"]["lut"].lower(),
        )

    def verify(self, raw, key, source_raw):
        observed = TableIdentity(key.band, key.resolution, key.spacecraft, key.digest)
        if observed != self or hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError("Observed LUT semantic/content identity differs")
        if raw != key.raw or raw != source_raw:
            raise ValueError("Observed LUT exact captured bytes differ")


def capture_sources(observations, *, byte_limit=1048576, record_limit=8):
    """Independently read declared raw resources once, within explicit host bounds.

    Paths are frozen for this qualification workload. Replacement or content
    changes require another capture; these reads are validation overhead and
    never contribute to prepared-owner verification counters.
    """
    declarations, sources = {}, {}
    for observation in observations:
        for config in observation["configurations"]:
            path = Path(config["paths"]["lut"]).resolve()
            digest = config["hashes"]["lut"].lower()
            declaration = str(path), digest
            if declaration in declarations:
                continue
            if len(declarations) >= record_limit:
                raise ValueError("Oracle source record bound exceeded")
            with path.open("rb") as source:
                raw = source.read(319489)
            if len(raw) not in (106496, 319488):
                raise ValueError("Oracle requires an entire original raw XDR table")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Oracle raw source differs from manifest")
            if digest in sources and sources[digest] != raw:
                raise ValueError("Oracle content digest collision")
            sources[digest] = raw
            if sum(map(len, sources.values())) > byte_limit:
                raise ValueError("Oracle source byte bound exceeded")
            declarations[declaration] = digest
    if not sources:
        raise ValueError("No oracle resources selected")
    return sources


class SampleComparison:
    """Own one copied pre-call query, bounded by max_pixels; finish once.

    Callers supply completed host arrays using the bound stream. No native
    normalized storage supplies expected values. Tolerances match the existing
    prepared-table sampling witness: rtol=8e-7, atol=2e-6 in each field's SI units.
    """

    def __init__(self, identity, raw, coordinates, shape, *, max_pixels=4096):
        if len(shape) != 2 or not 0 < np.prod(shape) <= max_pixels:
            raise ValueError("Nonempty bounded rank-two sample required")
        if len(coordinates) != len(COORDINATES):
            raise ValueError("All five pre-call coordinates are required")
        self.identity, self.raw = identity, raw
        self.coordinates = np.stack(
            [np.broadcast_to(value, shape).ravel() for value in coordinates], axis=1
        ).copy()
        self.shape = tuple(shape)
        self.query_sha256 = fingerprint(self.coordinates)
        self.finished = False

    def finish(self, fields):
        if self.finished:
            raise ValueError("Sample comparison already consumed")
        self.finished = True
        if len(fields) != len(FIELDS) or any(
            np.shape(value) != self.shape for value in fields
        ):
            raise ValueError("Six complete output fields are required")
        actual = np.stack([np.asarray(value).ravel() for value in fields], axis=1)
        expected = sample_raw(
            self.raw,
            band=self.identity.band,
            resolution=self.identity.resolution,
            coordinates=self.coordinates,
        )
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        np.testing.assert_allclose(actual, expected, rtol=8e-7, atol=2e-6)
        finite = np.isfinite(expected)
        if not finite.any():
            raise ValueError("Sample compared no finite coefficient values")
        return {
            "query_sha256": self.query_sha256,
            "output_sha256": fingerprint(actual),
            "pixels": len(actual),
            "compared_values": int(finite.sum()),
            "nan_values": int(np.isnan(expected).sum()),
            "max_absolute_error": float(
                np.max(np.abs(actual[finite] - expected[finite]))
            ),
        }


def normalized_payload(identity, raw):
    """Return all native knots in packed [VIS,sun,height,view,azimuth,term] order.

    Extents are [8,8,8,2,7,6]; term is contiguous. The existing original-XDR
    model alone computes values, including the height extension and SI scaling.
    Expected Float32 payload is 172032 bytes. No native table supplies knots.
    """
    axes = (
        [5, 7, 10, 15, 23, 40, 80, 120],
        np.arange(0, 71, 10),
        np.arange(0, 3.51, 0.5),
        [0, 10],
        np.arange(0, 181, 30),
    )
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(7168, 5)
    return sample_raw(
        raw, band=identity.band, resolution=identity.resolution, coordinates=points
    ).astype(np.float32)


def validate_payload_layout(payload):
    """Reject absent, empty, strided, reordered or non-Float32 storage before copy."""
    if (
        payload is None
        or payload.shape != (7168, 6)
        or payload.dtype != np.dtype("float32")
        or payload.strides != (24, 4)
        or payload.nbytes != 172032
    ):
        raise ValueError("Complete packed Float32 [7168,6] table required")


def compare_payload(identity, raw, payload):
    """Compare every live-table knot/field and NaN mask; retain only small evidence."""
    validate_payload_layout(payload)
    expected = normalized_payload(identity, raw)
    np.testing.assert_array_equal(np.isnan(payload), np.isnan(expected))
    np.testing.assert_allclose(payload, expected, rtol=8e-7, atol=2e-6)
    finite = np.isfinite(expected)
    if not finite.all():
        raise ValueError("Original normalized table must contain 43008 finite values")
    return {
        "knots": 7168,
        "fields": 6,
        "compared_values": int(finite.sum()),
        "payload_bytes": int(payload.nbytes),
        "shape": list(payload.shape),
        "strides_bytes": list(payload.strides),
        "dtype": payload.dtype.str,
        "storage_axes": [*COORDINATES, "term"],
        "output_sha256": fingerprint(payload),
        "expected_sha256": fingerprint(expected),
        "max_absolute_error": float(np.max(np.abs(payload - expected))),
    }


class Coverage:
    """Require independent sample evidence for every band and both DDV payloads.

    Every provider request is compared; request order and reuse count are not
    processing contracts. Output inventories separately establish selected modes.
    """

    def __init__(self, configurations):
        identities = [TableIdentity.configuration(c) for c in configurations]
        if not identities or len(set(identities)) != len(identities):
            raise ValueError("Nonempty distinct keys are required")
        self.expected = set(identities)
        self.samples, self.ddv = [], []

    def sample(self, identity, evidence):
        if identity not in self.expected:
            raise ValueError("Unexpected sample identity")
        if evidence["compared_values"] <= 0:
            raise ValueError("Empty coefficient comparison")
        self.samples.append((identity, evidence))

    def wrapper(self, evidence):
        payloads = evidence.get("payloads", [])
        if len(payloads) != 2 or any(
            item.get("compared_values") != 43008 or item.get("payload_bytes") != 172032
            for item in payloads
        ):
            raise ValueError("Both complete DDV payload populations are required")
        self.ddv.append(evidence)

    def finish(self):
        if {key for key, _ in self.samples} != self.expected or not self.ddv:
            raise ValueError("Incomplete actual sample/DDV comparisons")
        return {
            "final_samples": [{**vars(key), **value} for key, value in self.samples],
            "ddv_wrappers": self.ddv,
            "ddv_internal_search_coefficients_qualified": False,
            "physical_geometry_or_surface_qualified": False,
        }
