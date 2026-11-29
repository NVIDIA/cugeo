# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct

from .structures import (
    _Bitmap,
    _Buffer,
    _CrsPlanOptions,
    _DeviceResourceOptions,
    _Error,
    _FramePlanOptions,
    _GeocentricIo,
    _GeocentricPlan,
    _GeocentricPlanOptions,
    _HelmertCrsOptions,
    _HelmertIo,
    _HelmertPlan,
    _HelmertProfileOptions,
    _Io,
    _Io3d,
    _PlanOptions,
    _PreparationInfo,
)


def configure_signatures(lib: ct.CDLL) -> None:
    from .crs import configure_crs_signatures

    configure_crs_signatures(lib)
    lib.cugeo_proj_version.restype = ct.c_char_p
    lib.cugeo_proj_built_with_cuda.argtypes = []
    lib.cugeo_proj_built_with_cuda.restype = ct.c_uint32
    lib.cugeo_proj_plan_create.argtypes = [
        ct.POINTER(_PlanOptions),
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_plan_create.restype = ct.c_uint32
    lib.cugeo_proj_plan_create_crs.argtypes = [
        ct.POINTER(_CrsPlanOptions),
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_plan_create_crs.restype = ct.c_uint32
    lib.cugeo_proj_plan_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_plan_explain.restype = ct.c_uint32
    lib.cugeo_proj_capabilities.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_capabilities.restype = ct.c_uint32
    lib.cugeo_proj_transform_host.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Io),
        ct.c_size_t, ct.c_size_t, ct.POINTER(_PreparationInfo), ct.POINTER(_Error),
    ]
    lib.cugeo_proj_transform_host.restype = ct.c_uint32
    lib.cugeo_proj_device_resource_create.argtypes = [
        ct.POINTER(_DeviceResourceOptions),
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_device_resource_create.restype = ct.c_uint32
    lib.cugeo_proj_device_resource_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_device_resource_release.restype = None
    lib.cugeo_proj_prepare_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_prepare_cuda.restype = ct.c_uint32
    lib.cugeo_proj_prepared_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_prepared_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_prepared_explain.restype = ct.c_uint32
    lib.cugeo_proj_workspace_create.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_workspace_create.restype = ct.c_uint32
    lib.cugeo_proj_workspace_create_for_count.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_workspace_create_for_count.restype = ct.c_uint32
    lib.cugeo_proj_workspace_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_enqueue.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Io),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_enqueue.restype = ct.c_uint32
    lib.cugeo_proj_execution_query.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_execution_query.restype = ct.c_uint32
    lib.cugeo_proj_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    lib.cugeo_proj_execution_wait.restype = ct.c_uint32
    lib.cugeo_proj_execution_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_helmert_plan_from_profile_v1.argtypes = [
        ct.POINTER(_HelmertProfileOptions),
        ct.POINTER(_HelmertPlan),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_plan_from_profile_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_plan_from_crs_v1.argtypes = [
        ct.POINTER(_HelmertCrsOptions),
        ct.POINTER(_HelmertPlan),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_plan_from_crs_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_selection_explain_v1.argtypes = [
        ct.POINTER(_HelmertCrsOptions),
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_selection_explain_v1.restype = ct.c_uint32
    for name in (
        "cugeo_proj_helmert_enqueue_v1",
        "cugeo_proj_helmert_enqueue_fixed_q62_v1",
    ):
        function = getattr(lib, name)
        function.argtypes = [
            ct.POINTER(_HelmertPlan),
            ct.POINTER(_HelmertIo),
            ct.c_size_t,
            ct.c_size_t,
            ct.POINTER(_Error),
        ]
        function.restype = ct.c_uint32
    lib.cugeo_proj_helmert_enqueue_with_event_v1.argtypes = [
        ct.POINTER(_HelmertPlan),
        ct.POINTER(_HelmertIo),
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_uint32,
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_enqueue_with_event_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_completion_query_v1.argtypes = [
        ct.c_size_t,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_completion_query_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_completion_wait_v1.argtypes = [ct.c_size_t, ct.POINTER(_Error)]
    lib.cugeo_proj_helmert_completion_wait_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_prepare_cuda_v1.argtypes = [
        ct.POINTER(_HelmertPlan),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_prepare_cuda_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_prepared_release_v1.argtypes = [ct.c_void_p]
    lib.cugeo_proj_helmert_prepared_release_v1.restype = None
    lib.cugeo_proj_helmert_workspace_create_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_workspace_create_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_workspace_release_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_workspace_release_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_enqueue_prepared_v1.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_HelmertIo),
        ct.c_size_t,
        ct.c_uint32,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_enqueue_prepared_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_execution_query_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_execution_query_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_execution_wait_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_execution_wait_v1.restype = ct.c_uint32
    lib.cugeo_proj_helmert_execution_release_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_helmert_execution_release_v1.restype = ct.c_uint32
    lib.cugeo_proj_frame_plan_create.argtypes = [
        ct.POINTER(_FramePlanOptions),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_frame_plan_create.restype = ct.c_uint32
    lib.cugeo_proj_frame_plan_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_frame_plan_explain.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_frame_plan_explain.restype = ct.c_uint32
    lib.cugeo_proj_frame_selection_explain.argtypes = [
        ct.POINTER(_FramePlanOptions),
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_frame_selection_explain.restype = ct.c_uint32
    lib.cugeo_proj_frame_prepare_cuda.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_frame_prepare_cuda.restype = ct.c_uint32
    lib.cugeo_proj_frame_prepared_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_frame_workspace_create_for_count.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_frame_workspace_create_for_count.restype = ct.c_uint32
    lib.cugeo_proj_frame_workspace_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_frame_enqueue_3d.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Io3d),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_frame_enqueue_3d.restype = ct.c_uint32
    lib.cugeo_proj_frame_execution_query.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_frame_execution_query.restype = ct.c_uint32
    lib.cugeo_proj_frame_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    lib.cugeo_proj_frame_execution_wait.restype = ct.c_uint32
    lib.cugeo_proj_frame_execution_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_geocentric_plan_create_v1.argtypes = [
        ct.POINTER(_GeocentricPlanOptions),
        ct.POINTER(_GeocentricPlan),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_plan_create_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_plan_explain_v1.argtypes = [
        ct.POINTER(_GeocentricPlan),
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_plan_explain_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_selection_explain_v1.argtypes = [
        ct.POINTER(_GeocentricPlanOptions),
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_selection_explain_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_transform_host_v1.argtypes = [
        ct.POINTER(_GeocentricPlan),
        ct.POINTER(_GeocentricIo),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_transform_host_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_prepare_cuda.argtypes = [
        ct.POINTER(_GeocentricPlan),
        ct.c_size_t,
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_prepare_cuda.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_prepared_explain_v1.argtypes = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_prepared_explain_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_prepared_release_v1.argtypes = [ct.c_void_p]
    lib.cugeo_proj_geocentric_workspace_create_for_count_v1.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_workspace_create_for_count_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_workspace_release_v1.argtypes = [ct.c_void_p]
    lib.cugeo_proj_geocentric_enqueue_v1.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_GeocentricIo),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_enqueue_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_execution_query_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_execution_query_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_execution_wait_v1.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_geocentric_execution_wait_v1.restype = ct.c_uint32
    lib.cugeo_proj_geocentric_execution_release_v1.argtypes = [ct.c_void_p]
    _configure_resolution(lib)


def _configure_resolution(lib: ct.CDLL) -> None:
    string_out = [
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_resolution_create.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_resolution_create.restype = ct.c_uint32
    lib.cugeo_proj_resolution_load_record.argtypes = [
        ct.c_char_p,
        ct.c_char_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_resolution_load_record.restype = ct.c_uint32
    lib.cugeo_proj_resolution_explain.argtypes = string_out
    lib.cugeo_proj_resolution_explain.restype = ct.c_uint32
    lib.cugeo_proj_resolution_record.argtypes = string_out
    lib.cugeo_proj_resolution_record.restype = ct.c_uint32
    lib.cugeo_proj_resolution_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_resolution_dimensions.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_uint32),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_resolution_dimensions.restype = ct.c_uint32
    lib.cugeo_proj_resolution_executor.argtypes = [
        ct.c_void_p,
        ct.c_uint32,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_uint32),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_resolution_executor.restype = ct.c_uint32
    lib.cugeo_proj_plan_create_resolution.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_plan_create_resolution.restype = ct.c_uint32
    lib.cugeo_proj_host_transform_create.argtypes = [
        ct.c_void_p,
        ct.c_uint32,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_host_transform_create.restype = ct.c_uint32
    lib.cugeo_proj_host_transform_create_inverse.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_host_transform_create_inverse.restype = ct.c_uint32
    lib.cugeo_proj_host_transform_certify_rectangle.argtypes = [
        ct.c_void_p,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_host_transform_certify_rectangle.restype = ct.c_uint32
    lib.cugeo_proj_host_transform_3d.argtypes = [
        ct.c_void_p,
        ct.POINTER(_Io3d),
        ct.c_size_t, ct.c_size_t, ct.POINTER(_PreparationInfo), ct.POINTER(_Error),
    ]
    lib.cugeo_proj_host_transform_3d.restype = ct.c_uint32
    lib.cugeo_proj_host_transform_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_route_prepare_cuda.argtypes = [
        ct.c_void_p,
        ct.c_uint32,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_route_prepare_cuda.restype = ct.c_uint32
    lib.cugeo_proj_route_explain.argtypes = string_out
    lib.cugeo_proj_route_explain.restype = ct.c_uint32
    lib.cugeo_proj_route_prepared_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_route_workspace_create.argtypes = [
        ct.c_void_p,
        ct.c_size_t,
        ct.c_size_t,
        ct.c_size_t,
        ct.POINTER(_PreparationInfo),
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_route_workspace_create.restype = ct.c_uint32
    lib.cugeo_proj_route_workspace_release.argtypes = [ct.c_void_p]
    lib.cugeo_proj_route_enqueue.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.POINTER(_Io3d),
        ct.c_size_t,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_route_enqueue.restype = ct.c_uint32
    lib.cugeo_proj_route_execution_query.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.c_int),
        ct.POINTER(_Error),
    ]
    lib.cugeo_proj_route_execution_query.restype = ct.c_uint32
    lib.cugeo_proj_route_execution_wait.argtypes = [ct.c_void_p, ct.POINTER(_Error)]
    lib.cugeo_proj_route_execution_wait.restype = ct.c_uint32
    lib.cugeo_proj_route_execution_release.argtypes = [ct.c_void_p]
