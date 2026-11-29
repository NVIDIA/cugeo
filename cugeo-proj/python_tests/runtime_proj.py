# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The PROJ library that the loaded cugeo-proj library links, through ctypes.

That PROJ is the oracle of a run. Tests that grade against PROJ load it from
here, so the oracle is the same release and database as the library even when
another PROJ, such as PyPROJ's bundled one, is installed.
"""

import contextlib
import ctypes as ct
import functools

import cugeo.proj
from cugeo.proj._ffi.library import _library_path


class PJ_COORD(ct.Structure):
    _fields_ = [("v", ct.c_double * 4)]


PJ_FWD = 1


class _DlInfo(ct.Structure):
    _fields_ = [
        ("dli_fname", ct.c_char_p),
        ("dli_fbase", ct.c_void_p),
        ("dli_sname", ct.c_char_p),
        ("dli_saddr", ct.c_void_p),
    ]


_LIBC = ct.CDLL(None)
_LIBC.dladdr.argtypes = [ct.c_void_p, ct.POINTER(_DlInfo)]


@functools.cache
def runtime_proj() -> ct.CDLL:
    """The PROJ library the loaded cugeo-proj library links, the oracle of the run."""

    cugeo.proj.capabilities()
    # dlsym through the library's handle searches the library and then its
    # dependencies in load order, so it finds the PROJ the library binds,
    # whatever other PROJ the process has loaded.
    library = ct.CDLL(str(_library_path()))
    address = ct.cast(library.proj_context_create, ct.c_void_p).value
    info = _DlInfo()
    if not _LIBC.dladdr(ct.c_void_p(address), ct.byref(info)) or not info.dli_fname:
        raise AssertionError("cannot locate the PROJ that the cugeo-proj library binds")
    proj = ct.CDLL(info.dli_fname.decode())
    proj.proj_context_create.restype = ct.c_void_p
    proj.proj_context_destroy.argtypes = [ct.c_void_p]
    proj.proj_log_level.argtypes = [ct.c_void_p, ct.c_int]
    proj.proj_create_crs_to_crs.restype = ct.c_void_p
    proj.proj_create_crs_to_crs.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_void_p]
    proj.proj_destroy.argtypes = [ct.c_void_p]
    proj.proj_normalize_for_visualization.restype = ct.c_void_p
    proj.proj_normalize_for_visualization.argtypes = [ct.c_void_p, ct.c_void_p]
    proj.proj_trans.restype = PJ_COORD
    proj.proj_trans.argtypes = [ct.c_void_p, ct.c_int, PJ_COORD]
    proj.proj_trans_generic.restype = ct.c_size_t
    proj.proj_trans_generic.argtypes = [
        ct.c_void_p,
        ct.c_int,
        *[ct.c_void_p, ct.c_size_t, ct.c_size_t] * 4,
    ]
    proj.proj_get_suggested_operation.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, PJ_COORD]
    proj.proj_errno.argtypes = [ct.c_void_p]
    proj.proj_errno_reset.argtypes = [ct.c_void_p]
    proj.proj_context_get_database_path.restype = ct.c_char_p
    proj.proj_context_get_database_path.argtypes = [ct.c_void_p]
    proj.proj_context_set_database_path.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    proj.proj_context_set_enable_network.argtypes = [ct.c_void_p, ct.c_int]
    proj.proj_context_set_search_paths.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
    proj.proj_create.restype = ct.c_void_p
    proj.proj_create.argtypes = [ct.c_void_p, ct.c_char_p]
    proj.proj_create_operation_factory_context.restype = ct.c_void_p
    proj.proj_create_operation_factory_context.argtypes = [ct.c_void_p, ct.c_char_p]
    proj.proj_operation_factory_context_destroy.argtypes = [ct.c_void_p]
    for setter in (
        "proj_operation_factory_context_set_allow_ballpark_transformations",
        "proj_operation_factory_context_set_grid_availability_use",
        "proj_operation_factory_context_set_spatial_criterion",
    ):
        getattr(proj, setter).argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    proj.proj_create_operations.restype = ct.c_void_p
    proj.proj_create_operations.argtypes = [ct.c_void_p] * 4
    proj.proj_list_get_count.argtypes = [ct.c_void_p]
    proj.proj_list_get.restype = ct.c_void_p
    proj.proj_list_get.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    proj.proj_list_destroy.argtypes = [ct.c_void_p]
    proj.proj_get_name.restype = ct.c_char_p
    proj.proj_get_name.argtypes = [ct.c_void_p]
    proj.proj_coordoperation_get_grid_used_count.argtypes = [ct.c_void_p, ct.c_void_p]
    proj.proj_coordoperation_get_grid_used.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        *[ct.POINTER(ct.c_char_p)] * 4,
        *[ct.POINTER(ct.c_int)] * 3,
    ]
    proj.proj_coordoperation_has_ballpark_transformation.argtypes = [ct.c_void_p] * 2
    proj.proj_coordoperation_is_instantiable.argtypes = [ct.c_void_p] * 2
    for getter in ("proj_get_source_crs", "proj_get_target_crs", "proj_crs_get_coordinate_system"):
        getattr(proj, getter).restype = ct.c_void_p
        getattr(proj, getter).argtypes = [ct.c_void_p] * 2
    proj.proj_get_type.argtypes = [ct.c_void_p]
    proj.proj_crs_get_sub_crs.restype = ct.c_void_p
    proj.proj_crs_get_sub_crs.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    proj.proj_cs_get_axis_info.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        *[ct.c_void_p] * 3,
        ct.POINTER(ct.c_double),
        *[ct.c_void_p] * 3,
    ]
    proj.proj_as_projjson.restype = ct.c_char_p
    proj.proj_as_projjson.argtypes = [ct.c_void_p] * 3
    return proj


@contextlib.contextmanager
def resource_context(directory: str):
    """A context of the runtime PROJ that reads its default database, finds
    grids only in ``directory`` and has the network off, as a resolution with
    that resource directory does. Destroyed on exit."""

    proj = runtime_proj()
    default = proj.proj_context_create()
    if not default:
        raise AssertionError("PROJ context")
    try:
        database = proj.proj_context_get_database_path(default)
    finally:
        proj.proj_context_destroy(default)
    if not database:
        raise AssertionError("the runtime PROJ has no database")
    context = proj.proj_context_create()
    if not context:
        raise AssertionError("PROJ context")
    try:
        proj.proj_log_level(context, 0)
        proj.proj_context_set_enable_network(context, 0)
        proj.proj_context_set_search_paths(context, 1, (ct.c_char_p * 1)(directory.encode()))
        if proj.proj_context_set_database_path(context, database, None, None) != 1:
            raise AssertionError(f"PROJ cannot open its database {database!r}")
        yield context
    finally:
        proj.proj_context_destroy(context)


def grids_used(context: int, operation: int) -> list[tuple[str, bool]]:
    """The short name of each grid ``operation`` uses, and whether PROJ finds
    it with the search paths of ``context``."""

    proj = runtime_proj()
    names = []
    for grid in range(proj.proj_coordoperation_get_grid_used_count(context, operation)):
        fields = [ct.c_char_p() for _ in range(4)]
        flags = [ct.c_int() for _ in range(3)]
        if (
            proj.proj_coordoperation_get_grid_used(
                context, operation, grid, *map(ct.byref, fields), *map(ct.byref, flags)
            )
            != 1
            or not fields[0].value
        ):
            raise AssertionError(f"PROJ grid {grid}")
        names.append((fields[0].value.decode(), bool(flags[2].value)))
    return names
