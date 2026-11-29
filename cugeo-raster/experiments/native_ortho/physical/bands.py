# SPDX-FileCopyrightText: Copyright 2024-2025 CS GROUP
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sentinel-2 MSI band and detector definitions used by Sen2VM."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BandInfo:
    """One MSI band as Sen2VM's ``BandInfo`` enum defines it."""

    name: str
    number: str
    index: int
    resolution: int

    @property
    def focal_plane(self) -> str:
        return "SWIR" if self.name in {"B10", "B11", "B12"} else "VNIR"


BANDS: tuple[BandInfo, ...] = (
    BandInfo("B01", "1", 0, 60),
    BandInfo("B02", "2", 1, 10),
    BandInfo("B03", "3", 2, 10),
    BandInfo("B04", "4", 3, 10),
    BandInfo("B05", "5", 4, 20),
    BandInfo("B06", "6", 5, 20),
    BandInfo("B07", "7", 6, 20),
    BandInfo("B08", "8", 7, 10),
    BandInfo("B8A", "8A", 8, 20),
    BandInfo("B09", "9", 9, 60),
    BandInfo("B10", "10", 10, 60),
    BandInfo("B11", "11", 11, 20),
    BandInfo("B12", "12", 12, 20),
)
BAND_NAMES: tuple[str, ...] = tuple(band.name for band in BANDS)
DETECTORS: tuple[str, ...] = tuple(f"{number:02d}" for number in range(1, 13))
_BY_NAME = {band.name: band for band in BANDS}
# Bands whose viewing directions depend on the datastrip TDI configuration.
TDI_BANDS = frozenset({"B02", "B03", "B11", "B12"})


def band(name: str) -> BandInfo:
    return _BY_NAME[name]
