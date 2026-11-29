# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit CHW views over interleaved storage used by frozen pixel fixtures."""


def bip_fixture_empty(shape, dtype):
    import cupy as cp
    storage = cp.empty(shape, dtype=dtype)
    if len(shape) == 3:
        return storage.transpose(2, 0, 1)
    if len(shape) == 4:
        return storage.transpose(0, 3, 1, 2)
    return storage


def bip_fixture_full(shape, value, dtype):
    image = bip_fixture_empty(shape, dtype)
    image.fill(value)
    return image


def bip_chw_empty(shape, dtype):
    if len(shape) == 3:
        return bip_fixture_empty((shape[1], shape[2], shape[0]), dtype)
    return bip_fixture_empty(shape, dtype)


def fixture_pixels(image):
    if image.ndim == 3:
        return image.transpose(1, 2, 0)
    if image.ndim == 4:
        return image.transpose(0, 2, 3, 1)
    return image
