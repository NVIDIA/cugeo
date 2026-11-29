# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
from typing import Any

from ._ffi.buffers import (
    _device_bitmap,
    _device_buffer,
    _device_output_bitmap,
    _device_status,
)
from ._ffi.library import (
    _check,
    _epsg,
    _error,
    _lib,
    _refuse_unregistered,
    _string_call,
)
from ._ffi.structures import (
    _Bitmap,
    _Buffer,
    _HelmertCrsOptions,
    _HelmertIo,
    _HelmertPlan,
    _HelmertProfileOptions,
    UnsupportedError,
)
from ._streams import _device_stream
from .execution import HelmertCudaExecution

class HelmertTransformer:
    """An exact registered native geographic-domain 7/15-parameter operation."""

    _PROFILES = {
        "epsg-1840-qnd95-to-wgs84": 1,
        "epsg-8048-gda94-to-gda2020": 2,
        "epsg-7790-itrf2008-to-itrf2014": 3,
        "epsg-8970-itrf2014-to-nad83-2011": 4,
    }
    _OPERATIONS = {
        "epsg-1840-qnd95-to-wgs84": "DERIVED_FROM(EPSG):1840",
        "epsg-8048-gda94-to-gda2020": "EPSG:8048",
        "epsg-7790-itrf2008-to-itrf2014": "EPSG:7790",
        "epsg-8970-itrf2014-to-nad83-2011": "EPSG:8970",
    }

    def __init__(
        self,
        profile: str,
        *,
        direction: str = "forward",
        coordinate_epoch: float | None = None,
        per_row_epoch: bool = False,
    ):
        try:
            profile_code = self._PROFILES[profile]
        except KeyError as exc:
            raise UnsupportedError(f"unregistered Helmert profile: {profile}") from exc
        if direction not in ("forward", "inverse"):
            raise ValueError("direction must be 'forward' or 'inverse'")
        if profile_code <= 2:
            epoch_mode = 0
            if coordinate_epoch is not None or per_row_epoch:
                raise ValueError("static Helmert profiles do not accept an epoch")
            coordinate_epoch_value = 0.0
        else:
            if per_row_epoch and coordinate_epoch is not None:
                raise ValueError("select either a fixed epoch or per-row epochs")
            if not per_row_epoch and coordinate_epoch is None:
                raise ValueError("dynamic Helmert profiles require an epoch policy")
            epoch_mode = 2 if per_row_epoch else 1
            coordinate_epoch_value = (
                0.0 if coordinate_epoch is None else float(coordinate_epoch)
            )
        options = _HelmertProfileOptions(
            ct.sizeof(_HelmertProfileOptions),
            profile_code,
            0 if direction == "forward" else 1,
            epoch_mode,
            coordinate_epoch_value,
            (ct.c_uint32 * 4)(),
        )
        self._plan = _HelmertPlan()
        error = _error()
        _check(
            _lib().cugeo_proj_helmert_plan_from_profile_v1(
                ct.byref(options), ct.byref(self._plan), ct.byref(error)
            ),
            error,
        )
        self.profile = profile
        self.direction = direction
        self.per_row_epoch = per_row_epoch
        self._selection: dict[str, Any] | None = None

    @classmethod
    def from_profile(cls, profile: str, **kwargs: Any) -> "HelmertTransformer":
        return cls(profile, **kwargs)

    @classmethod
    def from_crs(
        cls, source: str | int, target: str | int, **kwargs: Any
    ) -> "HelmertTransformer":
        source_epsg, target_epsg = _epsg(source), _epsg(target)
        profiles = {
            (4614, 4979): "epsg-1840-qnd95-to-wgs84",
            (4283, 7843): "epsg-8048-gda94-to-gda2020",
            (7911, 7912): "epsg-7790-itrf2008-to-itrf2014",
            (7912, 6319): "epsg-8970-itrf2014-to-nad83-2011",
        }
        try:
            profile = profiles[(source_epsg, target_epsg)]
        except KeyError:
            _refuse_unregistered(
                (source, target), "PROJ-selected CRS operation is not registered"
            )
        transformer = cls(profile, **kwargs)
        options = _HelmertCrsOptions(
            ct.sizeof(_HelmertCrsOptions),
            source_epsg,
            target_epsg,
            0 if transformer.direction == "forward" else 1,
            int(transformer._plan.epoch_mode),
            float(transformer._plan.coordinate_epoch_year),
            1,
            0,
            0,
            0,
        )
        error = _error()
        _check(
            _lib().cugeo_proj_helmert_plan_from_crs_v1(
                ct.byref(options), ct.byref(transformer._plan), ct.byref(error)
            ),
            error,
        )
        transformer._selection = _string_call(
            _lib().cugeo_proj_helmert_selection_explain_v1, ct.byref(options)
        )
        return transformer

    def explain(self) -> dict[str, Any]:
        result = {
            "schema": "cugeo.proj.helmert-plan.v1",
            "profile": self.profile,
            "selected_operation": self._OPERATIONS[self.profile],
            "direction": self.direction,
            "dimensions": int(self._plan.dimensions),
            "method": f"EPSG:{self._plan.method_code}",
            "convention": (
                "position-vector" if self._plan.convention == 0 else "coordinate-frame"
            ),
            "epoch_mode": ("static", "fixed", "per-row")[self._plan.epoch_mode],
            "cuda_artifact": "cuda-c-helmert-fp64-v1",
        }
        if self._selection is not None:
            result["proj_selection"] = self._selection
        return result

    @_device_stream
    def transform_device(
        self,
        longitude: Any,
        latitude: Any,
        height: Any,
        *,
        epoch: Any | None = None,
        validity: Any | None = None,
        stream: Any | None = None,
        fixed_q62: bool = False,
    ) -> HelmertCudaExecution:
        import cupy as cp

        source_inputs = [longitude, latitude, height]
        if not all(isinstance(value, cp.ndarray) for value in source_inputs):
            raise TypeError("Helmert device execution accepts CuPy arrays explicitly")
        count = int(longitude.size)
        if any(
            value.ndim != 1
            or int(value.size) != count
            or (value.size and value.strides[0] <= 0)
            for value in source_inputs
        ):
            raise ValueError(
                "longitude, latitude, and height must be matching one-dimensional arrays"
            )
        if any(cp.iscomplexobj(value) for value in source_inputs):
            raise TypeError(
                "longitude, latitude, and height must contain real numeric values"
            )
        source_epoch = epoch
        if self.per_row_epoch:
            if not isinstance(epoch, cp.ndarray):
                raise TypeError("per-row epoch mode requires a CuPy epoch array")
            if (
                epoch.ndim != 1
                or int(epoch.size) != count
                or (epoch.size and epoch.strides[0] <= 0)
            ):
                raise ValueError(
                    "epoch must be a matching one-dimensional array"
                )
            if cp.iscomplexobj(epoch):
                raise TypeError("epoch must contain real numeric values")
        elif epoch is not None:
            raise ValueError("this profile does not consume per-row epochs")

        with stream:
            inputs = [cp.asarray(value, dtype=cp.float64) for value in source_inputs]
            if self.per_row_epoch:
                epoch = cp.asarray(epoch, dtype=cp.float64)
        if any(value.size and value.strides[0] < 8 for value in inputs) or (
            self.per_row_epoch and epoch.size and epoch.strides[0] < 8
        ):
            raise ValueError(
                "negative, broadcast, and sub-element strides are unsupported"
            )
        longitude, latitude, height = inputs
        with stream:
            outputs = [cp.empty(count, dtype=cp.float64) for _ in inputs]
            out_epoch = cp.empty(count, dtype=cp.float64) if self.per_row_epoch else None
            status = cp.empty(count, dtype=cp.uint8)
        owners: list[Any] = [
            *source_inputs,
            source_epoch,
            *inputs,
            *outputs,
            status,
            stream,
        ]
        empty_buffer = _Buffer()
        empty_bitmap = _Bitmap()
        input_bitmap = output_bitmap = empty_bitmap
        has_validity = 0
        if validity is not None:
            with stream:
                supplied = cp.asarray(validity)
            packed_count = (count + 7) // 8
            if (
                supplied.dtype == cp.uint8
                and supplied.ndim == 1
                and int(supplied.size) == packed_count
            ):
                valid = supplied
                packed = supplied
            else:
                with stream:
                    valid = cp.asarray(validity, dtype=cp.bool_)
                if valid.ndim != 1 or int(valid.size) != count:
                    raise ValueError("validity must match the coordinate count")
                with stream:
                    packed = cp.packbits(valid, bitorder="little")
            with stream:
                out_packed = _device_output_bitmap(packed)
            input_bitmap = _device_bitmap(packed, count)
            output_bitmap = _device_bitmap(out_packed, count)
            owners.extend([validity, valid, packed, out_packed])
            has_validity = 1
        io = _HelmertIo(
            ct.sizeof(_HelmertIo),
            0,
            _device_buffer(longitude),
            _device_buffer(latitude),
            _device_buffer(height),
            _device_buffer(epoch) if self.per_row_epoch else empty_buffer,
            _device_buffer(outputs[0]),
            _device_buffer(outputs[1]),
            _device_buffer(outputs[2]),
            _device_buffer(out_epoch) if self.per_row_epoch else empty_buffer,
            input_bitmap,
            output_bitmap,
            _device_status(status),
            has_validity,
            has_validity,
        )
        driver = ct.CDLL("libcuda.so.1")
        context = ct.c_void_p()
        if driver.cuCtxGetCurrent(ct.byref(context)) != 0 or not context.value:
            raise RuntimeError("CUDA unavailable: no current CUDA context")
        library = _lib()
        prepared = ct.c_void_p()
        workspace = ct.c_void_p()
        execution = ct.c_void_p()
        error = _error()
        try:
            _check(
                library.cugeo_proj_helmert_prepare_cuda_v1(
                    ct.byref(self._plan),
                    context.value,
                    ct.byref(prepared),
                    ct.byref(error),
                ),
                error,
            )
            error = _error()
            _check(
                library.cugeo_proj_helmert_workspace_create_v1(
                    prepared, ct.byref(workspace), ct.byref(error)
                ),
                error,
            )
            error = _error()
            _check(
                library.cugeo_proj_helmert_enqueue_prepared_v1(
                    prepared,
                    workspace,
                    ct.byref(io),
                    int(stream.ptr),
                    int(fixed_q62),
                    ct.byref(execution),
                    ct.byref(error),
                ),
                error,
            )
        except Exception:
            if workspace.value:
                cleanup_error = _error()
                released = (
                    library.cugeo_proj_helmert_workspace_release_v1(
                        workspace, ct.byref(cleanup_error)
                    )
                    == 0
                )
            else:
                released = True
            if prepared.value and released:
                library.cugeo_proj_helmert_prepared_release_v1(prepared)
            raise
        owners.extend([epoch, out_epoch, io, input_bitmap, output_bitmap])
        result = (
            (*outputs, out_epoch, status) if self.per_row_epoch else (*outputs, status)
        )
        return HelmertCudaExecution(
            execution, owners, result, prepared, workspace
        )

    def transform_arrow_device(self, *_args: Any, **_kwargs: Any) -> Any:
        raise UnsupportedError(
            "Arrow Device execution is not implemented for 3D/4D Helmert operations"
        )
