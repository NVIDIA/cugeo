# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Affine value admission and native pixel-corner coefficient order."""

from affine import Affine


def require_affine(value: Affine, name: str = "transform") -> Affine:
    if not isinstance(value, Affine):
        raise TypeError(f"{name} must be affine.Affine")
    return value


def to_native(value: Affine, name: str = "transform") -> tuple[float, ...]:
    return require_affine(value, name).to_gdal()


def from_native(values) -> Affine:
    return Affine.from_gdal(*values)
