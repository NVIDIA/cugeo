# SPDX-FileCopyrightText: Copyright 2024-2025 CS GROUP
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exceptions raised by the local satellite physical model."""

from __future__ import annotations


class Sen2VMError(RuntimeError):
    """Base class for Sen2VM-compatible geolocation errors."""


class Sen2VMConfigurationError(Sen2VMError, ValueError):
    """The configuration or parameters document is invalid."""


class Sen2VMInputError(Sen2VMError):
    """An input product, GIPP, DEM, or geoid is missing or malformed."""


class Sen2VMResourceLimitError(Sen2VMError):
    """Native physical resource admission or allocation was exhausted (status 3)."""


class UnsupportedSen2VMFeatureError(Sen2VMError, NotImplementedError):
    """The request uses a Sen2VM capability not implemented by the local model."""


class GridsExistError(Sen2VMError, FileExistsError):
    """Output grids already exist and overwriting was not requested."""


class Sen2VMDeviceError(Sen2VMError):
    """The CUDA device required for grid computation is unavailable."""


class InvalidRasterError(ValueError):
    """Malformed physical-model metadata or resource contents."""
