# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native omission admission before extension resource or CUDA activation."""

import ctypes as ct
from ... import _core


def require_extension():
    if _core.capabilities()["extensions"]["sentinel2"]:
        return
    library = _core._lib()
    query = library.cugeo_raster_surface_correction_workspace_bytes
    query.argtypes = [ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(_core._Error)]
    query.restype = ct.c_uint32
    size, error = ct.c_size_t(), _core._error()
    _core._check(query(1, 1, ct.byref(size), ct.byref(error)), error)
