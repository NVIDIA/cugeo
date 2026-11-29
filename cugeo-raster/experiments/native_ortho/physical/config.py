# SPDX-FileCopyrightText: Copyright 2024-2025 CS GROUP
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit local physical-model inputs; no output or image-processing policy."""
from dataclasses import dataclass
from pathlib import Path
import math
from physical.bands import BAND_NAMES, DETECTORS


@dataclass(frozen=True, slots=True, kw_only=True)
class GridSteps:
    bands_10m: float
    bands_20m: float
    bands_60m: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in (self.bands_10m,self.bands_20m,self.bands_60m)):
            raise ValueError('physical grid steps must be finite and positive')

    def for_resolution(self, resolution):
        return self.bands_10m if resolution == 10 else self.bands_20m if resolution == 20 else self.bands_60m


@dataclass(frozen=True, slots=True, kw_only=True)
class PhysicalConfiguration:
    l1b_product: Path
    gipp_folder: Path
    dem: Path
    geoid: Path
    steps: GridSteps
    operation: str = 'direct'
    auto_gipp_selection: bool = True
    deactivate_available_refining: bool = False
    deactivate_ins_raw_shift: bool = False
    iers: Path | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PhysicalParameters:
    detectors: tuple[str, ...]
    bands: tuple[str, ...]

    def __post_init__(self):
        if not self.detectors or not self.bands or len(set(self.detectors)) != len(self.detectors) or len(set(self.bands)) != len(self.bands):
            raise ValueError('physical request needs nonempty distinct bands and detectors')
        if not set(self.detectors) <= set(DETECTORS) or not set(self.bands) <= set(BAND_NAMES):
            raise ValueError('unknown physical sensor band or detector')
