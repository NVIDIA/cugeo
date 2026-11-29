# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct

from .structures import _Error, _PreparationInfo




def configure_crs_signatures(lib: ct.CDLL) -> None:
    handle = ct.c_void_p
    error = ct.POINTER(_Error)
    text_query = [ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_size_t), error]
    admission = [ct.c_size_t, ct.c_size_t, ct.POINTER(_PreparationInfo)]
    signatures = {
        "create": [ct.c_char_p, *admission, ct.POINTER(handle), error],
        "info": [handle, *admission, *text_query],
        "runtime": [handle, *text_query],
        "identify": [handle, ct.c_char_p, ct.c_int32, *text_query],
        "export": [handle, ct.c_uint32, *text_query],
        "equals": [handle, handle, ct.c_uint32, ct.POINTER(ct.c_uint32), error],
        "family": [handle, *admission, ct.POINTER(ct.c_uint32), error],
        "equivalent_epsg": [handle, ct.c_uint32, *admission, ct.POINTER(ct.c_uint32), error],
        "component": [handle, ct.c_uint32, ct.c_size_t, ct.POINTER(handle), error],
    }
    for name, arguments in signatures.items():
        function = getattr(lib, f"cugeo_proj_crs_{name}")
        function.argtypes = arguments
        function.restype = ct.c_uint32
    lib.cugeo_proj_crs_release.argtypes = [handle]
    lib.cugeo_proj_crs_release.restype = None
