# SPDX-FileCopyrightText: Copyright 2024-2025 CS GROUP
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct-location grid results."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math

import cupy as cp

from physical.transfer import TransferLedger


def validate_source_coverage(registration, shape, source_shape):
    """Require the positive-step physical lattice's outer band to cover a source."""
    x, y, sx, sy = registration
    rows, columns = shape
    height, width = source_shape
    if not all(math.isfinite(v) for v in registration) or min(sx, sy) <= 0 or min(rows, columns) < 2:
        raise ValueError('invalid physical lattice registration')
    if x > 0 or y > 0 or x+columns*sx < width or y+rows*sy < height:
        raise ValueError('physical lattice does not cover the full source domain')


@dataclass(frozen=True, slots=True)
class GranuleGridWindow:
    """Rows of a :class:`DirectLocationGrid` that belong to one granule.

    Consecutive granules share their boundary row, exactly as Sen2VM's grids do.

    Attributes:
        granule_id: Granule directory name.
        granule_path: Granule directory; the GeoTIFF goes to its ``GEO_DATA``.
        image_path: Band image whose name the GeoTIFF name derives from.
        first_line: First datastrip line of the granule at the band resolution.
        line_count: Granule lines at the band resolution.
        rows: Rows of :attr:`DirectLocationGrid.values` written for the granule.
        line_offset: ``LINE_OFFSET`` metadata value, relative to ``first_line``.
        origin_line: Line of the GeoTIFF's first row, in datastrip lines.
    """

    granule_id: str
    granule_path: Path
    image_path: Path
    first_line: int
    line_count: int
    rows: slice
    line_offset: float
    origin_line: float


@dataclass(frozen=True, slots=True, eq=False)
class DirectLocationGrid:
    """Direct-location grid of one band and detector, resident on the GPU.

    ``values`` has shape ``(3, rows, columns)`` and holds longitude and latitude
    in degrees and WGS84 ellipsoidal height in metres. Nodes without a terrain
    intersection are NaN. Row ``k`` of ``values`` is grid row ``first_row + k``
    of Sen2VM's datastrip-anchored lattice.

    Attributes:
        band: Band name, such as ``"B04"``.
        detector: Detector number, such as ``"06"``.
        step: Grid spacing in band pixels and lines.
        pixel_offset: Image column of grid column 0 (``PIXEL_OFFSET``).
        line_offset: Datastrip line of lattice row 0.
        first_row: Lattice row of ``values[:, 0]``.
        values: Device array ``(3, rows, columns)`` of float64.
        granules: Row windows of the granules the grid covers.
        vrt_path: Datastrip VRT that mosaics the granule GeoTIFFs.
        uncertified_nodes: Device scalar counting rays whose first terrain
            intersection could not be certified (diagnostic).
    """

    band: str
    detector: str
    step: float
    pixel_offset: float
    line_offset: float
    first_row: int
    values: cp.ndarray = field(repr=False)
    granules: tuple[GranuleGridWindow, ...]
    vrt_path: Path
    uncertified_nodes: cp.ndarray = field(repr=False)
    # The computing model's ledger, so that writing records the grid download.
    _ledger: TransferLedger | None = field(default=None, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        """Grid rows and columns."""
        return int(self.values.shape[1]), int(self.values.shape[2])

    def registered_grid(self, granule_id: str, *, source_shape: tuple[int, int]):
        """Borrow this band's longitude/latitude with granule-relative registration.

        ``source_shape`` is the band's physical ``(height, width)``. This keeps
        the full computed lattice and its registration; height is not consumed.
        Use the producer stream or an event when preparing the registered grid.
        """
        from warp import RegisteredGeolocationGrid
        matches = [w for w in self.granules if w.granule_id == granule_id]
        if len(matches) != 1 or source_shape[0] != matches[0].line_count:
            raise ValueError('one matching granule and its source shape are required')
        window = matches[0]
        offset = (self.pixel_offset, self.line_offset + self.first_row*self.step - window.first_line)
        validate_source_coverage((*offset, self.step, self.step), self.shape, source_shape)
        return RegisteredGeolocationGrid(self.values[0], self.values[1], source_shape,
            offset,
            (self.step, self.step), convention='pixel_center', x_nodata=-32768.)
