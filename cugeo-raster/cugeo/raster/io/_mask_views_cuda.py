# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Borrowed CUDA mask views preserving backing and producer facts."""

from .._ffi.errors import ResourceLimitError


class _ArrayView:
    def __init__(self, owner, interface):
        self.owner = owner
        self.data = getattr(owner, "data", None)
        self.__cuda_array_interface__ = interface


class _BandView(_ArrayView):
    def __init__(self, owner, descriptor, interface, band):
        super().__init__(owner, {
            **interface, "shape": (descriptor.height, descriptor.width),
            "strides": (descriptor.row_stride_bytes, descriptor.pixel_stride_bytes),
            "data": (descriptor.data + band * descriptor.band_stride_bytes, False),
        })


def _resource_error(message):
    error = ResourceLimitError(message, context={"origin": "binding"})
    error.code = 8
    raise error
