# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporal reducer and composite operation lifecycles."""

from __future__ import annotations

from .._affine import Affine, to_native

import ctypes as ct
import operator
from collections.abc import Mapping
from typing import Any, NamedTuple, Sequence

from .._ffi.arrays import (
    _composite_raster,
    _packed_host_array,
    _typed_pointer,
    _validity_bits,
)
from .._ffi.errors import CugeoRasterError, UnsupportedError
from .._ffi.facade import check as _check, library as _lib
from .._ffi.library import _abort_process, _close_raw_handle_or_abort
from .._ffi.lifecycle import HandleLifecycle
from .._ffi.structures import (
    _CompositeCandidateV1,
    _CompositeOptionsV1,
    _CompositeOutputV1,
    _CompositeTileV1,
    _DTYPES,
    _Raster,
    _ReducerOptionsV1,
)
from .._core import (
    _composite_compute_receipt,
    _error,
    _json_call,
)

_REDUCER_KINDS = {
    "first_valid": 1,
    "last_valid": 2,
    "minimum": 3,
    "maximum": 4,
    "sum": 5,
    "count": 6,
    "mean": 7,
    "variance": 8,
    "standard_deviation": 9,
    "argmin": 10,
    "argmax": 11,
    "best_pixel": 12,
    "maximum_index": 13,
    "exact_quantile": 14,
    "medoid": 15,
    "gap_fill": 16,
}
_DIRECTIONS = {"min": 1, "minimize": 1, "max": 2, "maximize": 2}
_OUTPUT_PRECISIONS = {"native": 1, "float64": 2, "f64": 2}
_ACCUMULATION_PRECISIONS = {
    "checked_u64": 1,
    "uint64": 1,
    "float64": 2,
    "f64": 2,
}
_VARIANCE_MODES = {"population": 1, "sample": 2}
_REDUCER_LIFECYCLE = HandleLifecycle("_reducer")
_COMPOSITE_PLAN_LIFECYCLE = HandleLifecycle("_plan")
_HOST_SESSION_LIFECYCLE = HandleLifecycle(
    "_session", retained=(("workspace", None),)
)


def _choice(value: str, choices: Mapping[str, int], name: str) -> int:
    try:
        return choices[value.lower()]
    except (AttributeError, KeyError) as error:
        raise ValueError(
            f"unknown {name} {value!r}; choose from {tuple(choices)}"
        ) from error


def _tie_policy(tie_break: Sequence[str]) -> tuple[int, int]:
    if isinstance(tie_break, str):
        tie_break = (tie_break,)
    time = 3
    ordinal = 1
    for item in tie_break:
        normalized = item.lower().replace("-", "_")
        if normalized in ("earlier", "earliest"):
            time = 1
        elif normalized in ("later", "latest"):
            time = 2
        elif normalized in ("ignore_time", "no_time"):
            time = 3
        elif normalized in ("lower_ordinal", "first_ordinal"):
            ordinal = 1
        elif normalized in ("higher_ordinal", "last_ordinal"):
            ordinal = 2
        elif normalized == "scene_id":
            # Native v1 always uses the lowest stable scene ID as the final tie.
            continue
        else:
            raise ValueError(f"unknown tie-break policy {item!r}")
    return time, ordinal


class Reducer:
    """Immutable temporal reducer specification with an opaque native handle.

    ``bands`` and ``dtype`` may be deferred until the reducer is attached to a
    :class:`Composite`, which keeps reducer policy independent of output-grid
    construction while preserving a fully validated native handle.
    """

    def __init__(
        self,
        kind: str,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        fill: float = 0,
        accumulation: str = "float64",
        output: str = "native",
        variance: str = "population",
        direction: str = "min",
        qa: str = "min",
        score: str = "max",
        metric: str = "min",
        tie_break: Sequence[str] = ("earlier", "lower_ordinal", "scene_id"),
        quantile: float = 0.5,
        target_timestamp: int | None = None,
        provenance: bool = False,
        selected_key: bool = False,
        uncertainty: bool = False,
    ) -> None:
        import numpy as np

        if kind not in _REDUCER_KINDS:
            raise ValueError(f"unknown reducer kind {kind!r}")
        if bands is not None:
            bands = operator.index(bands)
            if bands <= 0 or bands > 0xFFFFFFFF:
                raise ValueError("bands must be in [1, 2**32 - 1]")
        if dtype is not None:
            dtype = np.dtype(dtype)
            if str(dtype) not in _DTYPES or not dtype.isnative:
                raise UnsupportedError(
                    "reducer dtype must be native uint8, uint16, or float32"
                )
        if (bands is None) != (dtype is None):
            raise ValueError(
                "bands and dtype must either both be supplied or both be deferred"
            )
        tie_time, tie_ordinal = _tie_policy(tie_break)
        self.kind = kind
        self.bands = bands
        self.dtype = dtype
        self.fill = float(fill)
        self.accumulation = accumulation
        self.output_precision = output
        self.variance_mode = variance
        self.direction = direction
        self.qa_direction = qa
        self.score_direction = score
        self.metric_direction = metric
        self.tie_break = tuple(tie_break)
        self.quantile = float(quantile)
        self.target_timestamp = target_timestamp
        self.provenance = bool(provenance)
        self.selected_key = bool(selected_key)
        self.uncertainty = bool(uncertainty)
        self._tie_time = tie_time
        self._tie_ordinal = tie_ordinal
        self._reducer = ct.c_void_p()
        self.result_dtype: Any | None = None
        if bands is not None and dtype is not None:
            self._bind(bands, dtype)

    def _bind(self, bands: int, dtype: Any) -> None:
        import numpy as np

        bands = operator.index(bands)
        dtype = np.dtype(dtype)
        if bands <= 0 or bands > 0xFFFFFFFF:
            raise ValueError("bands must be in [1, 2**32 - 1]")
        if str(dtype) not in _DTYPES or not dtype.isnative:
            raise UnsupportedError(
                "reducer dtype must be native uint8, uint16, or float32"
            )
        if self._reducer:
            if self.bands != bands or self.dtype != dtype:
                raise ValueError("reducer is already bound to another raster schema")
            return
        accumulation = self.accumulation
        if accumulation == "auto":
            accumulation = "float64" if dtype == np.dtype(np.float32) else "checked_u64"
        output_code = _choice(
            self.output_precision, _OUTPUT_PRECISIONS, "output precision"
        )
        options = _ReducerOptionsV1()
        options.abi_size = ct.sizeof(_ReducerOptionsV1)
        options.kind = _REDUCER_KINDS[self.kind]
        options.bands = bands
        options.dtype = _DTYPES[str(dtype)]
        options.key_dtype = _DTYPES[str(dtype)]
        options.accumulation_precision = _choice(
            accumulation, _ACCUMULATION_PRECISIONS, "accumulation precision"
        )
        options.output_precision = output_code
        options.variance_mode = _choice(
            self.variance_mode, _VARIANCE_MODES, "variance mode"
        )
        options.key_direction = _choice(self.direction, _DIRECTIONS, "key direction")
        options.tie_time = self._tie_time
        options.tie_ordinal = self._tie_ordinal
        options.qa_direction = _choice(self.qa_direction, _DIRECTIONS, "QA direction")
        options.score_direction = _choice(
            self.score_direction, _DIRECTIONS, "score direction"
        )
        options.metric_direction = _choice(
            self.metric_direction, _DIRECTIONS, "metric direction"
        )
        options.has_target_timestamp = self.target_timestamp is not None
        options.quantile = self.quantile
        options.target_timestamp = (
            0
            if self.target_timestamp is None
            else operator.index(self.target_timestamp)
        )
        options.fill = self.fill
        result_dtype = np.dtype(np.float64) if output_code == 2 else dtype
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_reducer_create(
                    ct.byref(options), ct.byref(self._reducer), ct.byref(error)
                ),
                error,
            )
            self.bands = bands
            self.dtype = dtype
            self.result_dtype = result_dtype
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_reducer_close_v1,
                self._reducer,
                cleanup_error,
            )
            raise

    @classmethod
    def first_valid(
        cls, bands: int | None = None, dtype: Any | None = None, **options: Any
    ) -> "Reducer":
        return cls("first_valid", bands, dtype, **options)

    @classmethod
    def last_valid(
        cls, bands: int | None = None, dtype: Any | None = None, **options: Any
    ) -> "Reducer":
        return cls("last_valid", bands, dtype, **options)

    @classmethod
    def minimum(
        cls, bands: int | None = None, dtype: Any | None = None, **options: Any
    ) -> "Reducer":
        return cls("minimum", bands, dtype, **options)

    per_band_min = minimum

    @classmethod
    def maximum(
        cls, bands: int | None = None, dtype: Any | None = None, **options: Any
    ) -> "Reducer":
        return cls("maximum", bands, dtype, **options)

    per_band_max = maximum

    @classmethod
    def sum(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        accumulation: str = "auto",
        output: str = "native",
        **options: Any,
    ) -> "Reducer":
        return cls(
            "sum", bands, dtype, accumulation=accumulation, output=output, **options
        )

    @classmethod
    def count(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        output: str = "native",
        **options: Any,
    ) -> "Reducer":
        return cls("count", bands, dtype, output=output, **options)

    @classmethod
    def mean(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        accumulation: str = "auto",
        output: str = "float64",
        **options: Any,
    ) -> "Reducer":
        return cls(
            "mean", bands, dtype, accumulation=accumulation, output=output, **options
        )

    @classmethod
    def variance(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        mode: str = "population",
        output: str = "float64",
        uncertainty: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "variance",
            bands,
            dtype,
            variance=mode,
            output=output,
            uncertainty=uncertainty,
            **options,
        )

    @classmethod
    def standard_deviation(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        mode: str = "population",
        output: str = "float64",
        uncertainty: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "standard_deviation",
            bands,
            dtype,
            variance=mode,
            output=output,
            uncertainty=uncertainty,
            **options,
        )

    @classmethod
    def argmin(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        provenance: bool = False,
        selected_key: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "argmin",
            bands,
            dtype,
            provenance=provenance,
            selected_key=selected_key,
            **options,
        )

    @classmethod
    def argmax(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        provenance: bool = False,
        selected_key: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "argmax",
            bands,
            dtype,
            provenance=provenance,
            selected_key=selected_key,
            **options,
        )

    @classmethod
    def best_pixel(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        quality: str = "max",
        qa: str = "min",
        metric: str = "min",
        provenance: bool = False,
        selected_key: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "best_pixel",
            bands,
            dtype,
            score=quality,
            qa=qa,
            metric=metric,
            provenance=provenance,
            selected_key=selected_key,
            **options,
        )

    @classmethod
    def maximum_index(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        provenance: bool = False,
        selected_key: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "maximum_index",
            bands,
            dtype,
            provenance=provenance,
            selected_key=selected_key,
            **options,
        )

    @classmethod
    def exact_quantile(
        cls,
        dtype: Any | None = None,
        *,
        quantile: float = 0.5,
        output: str = "float64",
        selected_key: bool = False,
        **options: Any,
    ) -> "Reducer":
        bands = None if dtype is None else 1
        return cls(
            "exact_quantile",
            bands,
            dtype,
            quantile=quantile,
            output=output,
            selected_key=selected_key,
            **options,
        )

    @classmethod
    def medoid(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        provenance: bool = False,
        selected_key: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "medoid",
            bands,
            dtype,
            provenance=provenance,
            selected_key=selected_key,
            **options,
        )

    @classmethod
    def gap_fill(
        cls,
        bands: int | None = None,
        dtype: Any | None = None,
        *,
        direction: str = "min",
        target_timestamp: int | None = None,
        provenance: bool = False,
        selected_key: bool = False,
        **options: Any,
    ) -> "Reducer":
        return cls(
            "gap_fill",
            bands,
            dtype,
            direction=direction,
            target_timestamp=target_timestamp,
            provenance=provenance,
            selected_key=selected_key,
            **options,
        )

    @property
    def passes(self) -> int:
        if self.kind == "medoid":
            return 2
        if self.kind == "exact_quantile":
            if self.dtype is None:
                raise CugeoRasterError("quantile reducer is not bound to a dtype")
            return {"uint8": 2, "uint16": 4, "float32": 8}[str(self.dtype)]
        return 1

    def explain(self) -> dict[str, Any]:
        if not self._reducer:
            raise CugeoRasterError(
                "reducer must be bound through Composite before explain"
            )
        return _json_call(_lib().cugeo_raster_reducer_explain, self._reducer)

    def close(self) -> None:
        _REDUCER_LIFECYCLE.close(
            self, _lib().cugeo_raster_reducer_close_v1, _error, _check
        )

    def __enter__(self) -> "Reducer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _REDUCER_LIFECYCLE.finalize(self, _abort)


class CompositeResult(NamedTuple):
    """Caller-owned composite arrays; ``status`` uses CompositePixelStatus codes."""

    data: Any
    validity: Any
    status: Any
    count: Any
    scene_id: Any | None
    timestamp: Any | None
    scene_ordinal: Any | None
    selected_key: Any | None
    uncertainty: Any | None
    receipt: dict[str, Any]


def _composite_tile(tile: tuple[int, int, int, int]) -> _CompositeTileV1:
    x, y, width, height = (operator.index(value) for value in tile)
    if min(x, y) < 0 or width <= 0 or height <= 0:
        raise ValueError("tile needs a nonnegative origin and positive extent")
    descriptor = _CompositeTileV1()
    descriptor.abi_size = ct.sizeof(_CompositeTileV1)
    descriptor.x = x
    descriptor.y = y
    descriptor.width = width
    descriptor.height = height
    return descriptor


class Composite:
    """Reusable plan for bounded-memory, already-aligned host candidates."""

    def __init__(
        self,
        output: Sequence[int] | Mapping[str, Any],
        *,
        bands: int | None = None,
        dtype: Any | None = None,
        reducer: Reducer,
        transform: Affine = Affine.identity(),
        epsg: int | None = None,
        memory_budget: int | None = None,
        provenance: bool | None = None,
        selected_key: bool | None = None,
        uncertainty: bool | None = None,
        retain_upstream_failures: bool = True,
    ) -> None:
        import numpy as np

        scalar_output = isinstance(output, Mapping) or len(output) == 2
        if isinstance(output, Mapping):
            width = operator.index(output["width"])
            height = operator.index(output["height"])
            bands = output.get("bands", bands)
            dtype = output.get("dtype", dtype)
            transform = output.get("transform", transform)
            epsg = output.get("epsg", epsg)
        else:
            shape = tuple(operator.index(value) for value in output)
            if len(shape) == 2:
                height, width = shape
            elif len(shape) == 3:
                shape_bands, height, width = shape
                if bands is not None and operator.index(bands) != shape_bands:
                    raise ValueError("bands disagrees with the output shape")
                bands = shape_bands
            else:
                raise ValueError(
                    "output must be HW, CHW, or a grid mapping"
                )
        if bands is None or dtype is None:
            raise ValueError("bands and dtype are required when absent from output")
        bands = operator.index(bands)
        dtype = np.dtype(dtype)
        coefficients = to_native(transform)
        if width <= 0 or height <= 0:
            raise ValueError("output width and height must be positive")
        reducer._bind(bands, dtype)
        requested_provenance = (
            reducer.provenance if provenance is None else bool(provenance)
        )
        requested_key = (
            reducer.selected_key if selected_key is None else bool(selected_key)
        )
        requested_uncertainty = (
            reducer.uncertainty if uncertainty is None else bool(uncertainty)
        )
        products = (
            (0x7 if requested_provenance else 0)
            | (0x8 if requested_key else 0)
            | (0x10 if requested_uncertainty else 0)
        )
        if memory_budget is not None:
            memory_budget = operator.index(memory_budget)
            if memory_budget <= 0:
                raise ValueError("memory_budget must be positive")
        options = _CompositeOptionsV1()
        options.abi_size = ct.sizeof(_CompositeOptionsV1)
        options.output_width = width
        options.output_height = height
        options.output_bands = bands
        options.output_dtype = _DTYPES[str(dtype)]
        options.candidate_dtype = _DTYPES[str(dtype)]
        options.candidate_bands = bands
        options.output_transform = (ct.c_double * 6)(*coefficients)
        options.has_output_epsg = epsg is not None
        options.output_epsg = 0 if epsg is None else operator.index(epsg)
        options.scene_order = 2
        options.duplicate_scenes = 2
        options.upstream_failures = 2 if retain_upstream_failures else 1
        options.products = products
        options.has_max_workspace_bytes = memory_budget is not None
        options.max_workspace_bytes = 0 if memory_budget is None else memory_budget
        self._plan = ct.c_void_p()
        self._output_dimensions = (height, width, bands)
        self.output_shape = (height, width) if scalar_output and bands == 1 else (bands, height, width)
        self.dtype = dtype
        self.reducer = reducer
        self.transform = transform
        self.epsg = epsg
        self.memory_budget = memory_budget
        self._products = products
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_composite_plan_create(
                    ct.byref(options),
                    reducer._reducer,
                    ct.byref(self._plan),
                    ct.byref(error),
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_composite_plan_close_v1,
                self._plan,
                cleanup_error,
            )
            raise

    def _tile(self, tile: tuple[int, int, int, int] | None) -> _CompositeTileV1:
        if tile is None:
            tile = (0, 0, self._output_dimensions[1], self._output_dimensions[0])
        return _composite_tile(tile)

    def explain(self) -> dict[str, Any]:
        return _json_call(_lib().cugeo_raster_composite_plan_explain, self._plan)

    def dispatch_plan(self) -> dict[str, Any]:
        """Plan-time layout dispatch and conversion contract."""
        return _composite_compute_receipt(
            _lib().cugeo_raster_composite_plan_compute_receipt_v2, self._plan
        )

    def state_layout(
        self, tile: tuple[int, int, int, int] | None = None
    ) -> dict[str, int]:
        c_tile = self._tile(tile)
        required = ct.c_size_t()
        alignment = ct.c_size_t()
        error = _error()
        _check(
            _lib().cugeo_raster_composite_plan_state_bytes(
                self._plan,
                ct.byref(c_tile),
                ct.byref(required),
                ct.byref(alignment),
                ct.byref(error),
            ),
            error,
        )
        return {"bytes": required.value, "alignment": alignment.value}

    def state_bytes(self, tile: tuple[int, int, int, int] | None = None) -> int:
        return self.state_layout(tile)["bytes"]

    def tiles(
        self,
        *,
        preferred_shape: tuple[int, int] = (1024, 1024),
        memory_budget: int,
    ) -> dict[str, Any]:
        height, width = (operator.index(value) for value in preferred_shape)
        return _json_call(
            _lib().cugeo_raster_composite_plan_tiles,
            self._plan,
            width,
            height,
            operator.index(memory_budget),
        )

    def host_session(
        self,
        tile: tuple[int, int, int, int] | None = None,
        *,
        workspace: Any | None = None,
    ) -> "CompositeHostSession":
        return CompositeHostSession(self, self._tile(tile), workspace)

    def compose(
        self,
        observations: Any,
        tile: tuple[int, int, int, int] | None = None,
        *,
        workspace: Any | None = None,
    ) -> CompositeResult:
        """Reduce a reiterable of mapping-like observations without a scene cube."""
        with self.host_session(tile, workspace=workspace) as session:
            for pass_index in range(self.reducer.passes):
                for observation in observations:
                    if isinstance(observation, Mapping):
                        session.accumulate(**observation)
                    else:
                        session.accumulate(
                            observation.data,
                            validity=getattr(observation, "validity", None),
                            quality=getattr(observation, "quality", None),
                            scene_id=observation.id,
                            timestamp=observation.time,
                        )
                if pass_index + 1 < self.reducer.passes:
                    session.next_pass()
            return session.finalize()

    def close(self) -> None:
        _COMPOSITE_PLAN_LIFECYCLE.close(
            self, _lib().cugeo_raster_composite_plan_close_v1, _error, _check
        )

    def __enter__(self) -> "Composite":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _COMPOSITE_PLAN_LIFECYCLE.finalize(self, _abort)


def _timestamp_value(value: Any) -> int:
    import datetime
    import numpy as np

    if isinstance(value, np.datetime64):
        return int(value.astype("datetime64[ns]").astype(np.int64))
    if isinstance(value, datetime.datetime):
        if value.tzinfo is None:
            raise ValueError(
                "naive datetime timestamps are ambiguous; supply a timezone"
            )
        return int(value.timestamp() * 1_000_000_000)
    return operator.index(value)


class CompositeHostSession:
    """One tile's synchronous streaming reducer over caller-owned workspace."""

    def __init__(
        self, plan: Composite, tile: _CompositeTileV1, workspace: Any | None
    ) -> None:
        import numpy as np

        layout = plan.state_layout((tile.x, tile.y, tile.width, tile.height))
        if workspace is None:
            workspace = np.empty(layout["bytes"], dtype=np.uint8)
        if not isinstance(workspace, np.ndarray):
            raise TypeError("workspace must be a NumPy array")
        if (
            workspace.dtype != np.dtype(np.uint8)
            or workspace.ndim != 1
            or not workspace.flags.c_contiguous
            or not workspace.flags.writeable
        ):
            raise ValueError(
                "workspace must be writable contiguous one-dimensional uint8"
            )
        if workspace.nbytes < layout["bytes"]:
            raise ValueError(f"workspace needs at least {layout['bytes']} bytes")
        if int(workspace.ctypes.data) % layout["alignment"]:
            raise ValueError(
                f"workspace must be aligned to {layout['alignment']} bytes"
            )
        self._session = ct.c_void_p()
        self.plan = plan
        self.tile = (tile.x, tile.y, tile.width, tile.height)
        self.workspace = workspace
        self._pixels = tile.width * tile.height
        self._shape = (tile.height, tile.width)
        self._next_ordinal = 0
        self._finalized = False
        library = _lib()
        error = _error()
        cleanup_error = _error()
        try:
            _check(
                library.cugeo_raster_composite_host_begin(
                    plan._plan,
                    ct.byref(tile),
                    int(workspace.ctypes.data),
                    workspace.nbytes,
                    ct.byref(self._session),
                    ct.byref(error),
                ),
                error,
            )
        except BaseException:
            _close_raw_handle_or_abort(
                library.cugeo_raster_composite_host_session_close_v1,
                self._session,
                cleanup_error,
            )
            raise

    def accumulate(
        self,
        data: Any,
        *,
        validity: Any | None = None,
        status: Any | None = None,
        quality: Any | None = None,
        index: Any | None = None,
        key: Any | None = None,
        qa_class: Any | None = None,
        score: Any | None = None,
        metric: Any | None = None,
        scene_id: int,
        timestamp: Any = 0,
        source_ordinal: int | None = None,
        ordinal: int | None = None,
    ) -> None:
        if not self._session or self._finalized:
            raise CugeoRasterError("composite host session is closed or finalized")
        raster = _composite_raster(data, writable=False)
        if (raster.height, raster.width, raster.bands) != (
            self.tile[3],
            self.tile[2],
            self.plan._output_dimensions[2],
        ) or str(data.dtype) != str(self.plan.dtype):
            raise ValueError(
                "candidate data shape or dtype does not match the session tile"
            )
        validity = _validity_bits(validity, self._shape)
        status = _packed_host_array(status, "uint8", self._pixels, "status")
        if quality is not None:
            if self.plan.reducer.kind == "best_pixel":
                if score is not None:
                    raise ValueError("quality and score are aliases; supply only one")
                score = quality
            else:
                if key is not None:
                    raise ValueError("quality and key are aliases; supply only one")
                key = quality
        if index is not None:
            if key is not None:
                raise ValueError("index and key are aliases; supply only one")
            key = index
        key = _packed_host_array(key, "float64", self._pixels, "key")
        qa_class = _packed_host_array(qa_class, "uint32", self._pixels, "qa_class")
        score = _packed_host_array(score, "float64", self._pixels, "score")
        metric = _packed_host_array(metric, "float64", self._pixels, "metric")
        if source_ordinal is not None and ordinal is not None:
            raise ValueError("source_ordinal and ordinal are aliases; supply only one")
        selected_ordinal = ordinal if ordinal is not None else source_ordinal
        if selected_ordinal is None:
            selected_ordinal = self._next_ordinal
        selected_ordinal = operator.index(selected_ordinal)
        descriptor = _CompositeCandidateV1()
        descriptor.abi_size = ct.sizeof(_CompositeCandidateV1)
        descriptor.values = raster
        descriptor.validity = _typed_pointer(validity, ct.c_uint8)
        descriptor.validity_bytes = 0 if validity is None else validity.nbytes
        descriptor.status = _typed_pointer(status, ct.c_uint8)
        descriptor.status_bytes = 0 if status is None else status.nbytes
        descriptor.key = _typed_pointer(key, ct.c_double)
        descriptor.key_bytes = 0 if key is None else key.nbytes
        descriptor.qa_class = _typed_pointer(qa_class, ct.c_uint32)
        descriptor.qa_class_bytes = 0 if qa_class is None else qa_class.nbytes
        descriptor.score = _typed_pointer(score, ct.c_double)
        descriptor.score_bytes = 0 if score is None else score.nbytes
        descriptor.metric = _typed_pointer(metric, ct.c_double)
        descriptor.metric_bytes = 0 if metric is None else metric.nbytes
        descriptor.scene_id = operator.index(scene_id)
        descriptor.timestamp = _timestamp_value(timestamp)
        descriptor.scene_ordinal = selected_ordinal
        error = _error()
        _check(
            _lib().cugeo_raster_composite_host_accumulate(
                self._session, ct.byref(descriptor), ct.byref(error)
            ),
            error,
        )
        self._next_ordinal += 1

    def next_pass(self) -> None:
        error = _error()
        _check(
            _lib().cugeo_raster_composite_host_next_pass(self._session, ct.byref(error)),
            error,
        )
        self._next_ordinal = 0

    def receipt(self) -> dict[str, Any]:
        if not self._session:
            raise CugeoRasterError("composite host session is closed")
        return _json_call(_lib().cugeo_raster_composite_host_receipt, self._session)

    def receipt_v2(self) -> dict[str, Any]:
        """Layout, route, transfer, resource, and timing receipt."""
        if not self._session:
            raise CugeoRasterError("composite host session is closed")
        return _composite_compute_receipt(
            _lib().cugeo_raster_composite_host_compute_receipt_v2, self._session
        )

    def finalize(self) -> CompositeResult:
        import numpy as np

        shape = (self._shape if len(self.plan.output_shape) == 2 else
                 (self.plan._output_dimensions[2], *self._shape))
        data = np.empty(shape, dtype=self.plan.reducer.result_dtype)
        validity = np.zeros((self._pixels + 7) // 8, dtype=np.uint8)
        status = np.empty(self._shape, dtype=np.uint8)
        count = np.empty(self._shape, dtype=np.uint64)
        scene_id = (
            np.empty(self._shape, dtype=np.uint64)
            if self.plan._products & 0x1
            else None
        )
        timestamp = (
            np.empty(self._shape, dtype=np.int64) if self.plan._products & 0x2 else None
        )
        scene_ordinal = (
            np.empty(self._shape, dtype=np.uint64)
            if self.plan._products & 0x4
            else None
        )
        selected_key = (
            np.empty(self._shape, dtype=np.float64)
            if self.plan._products & 0x8
            else None
        )
        uncertainty = (
            np.empty(shape, dtype=self.plan.reducer.result_dtype)
            if self.plan._products & 0x10
            else None
        )
        return self.finalize_into(
            data,
            validity,
            status,
            count,
            scene_id=scene_id,
            timestamp=timestamp,
            scene_ordinal=scene_ordinal,
            selected_key=selected_key,
            uncertainty=uncertainty,
        )

    def finalize_into(
        self,
        data: Any,
        validity: Any,
        status: Any,
        count: Any,
        *,
        scene_id: Any | None = None,
        timestamp: Any | None = None,
        scene_ordinal: Any | None = None,
        selected_key: Any | None = None,
        uncertainty: Any | None = None,
    ) -> CompositeResult:
        if not self._session or self._finalized:
            raise CugeoRasterError("composite host session is closed or finalized")
        destination = _composite_raster(data, writable=True)
        expected_dtype = self.plan.reducer.result_dtype
        if (destination.height, destination.width, destination.bands) != (
            self.tile[3],
            self.tile[2],
            self.plan._output_dimensions[2],
        ) or data.dtype != expected_dtype:
            raise ValueError("destination shape or dtype does not match reducer output")
        validity = _packed_host_array(
            validity, "uint8", (self._pixels + 7) // 8, "validity", writable=True
        )
        status = _packed_host_array(
            status, "uint8", self._pixels, "status", writable=True
        )
        count = _packed_host_array(
            count, "uint64", self._pixels, "count", writable=True
        )
        if validity is None or status is None or count is None:
            raise ValueError("validity, status, and count outputs are required")
        scene_id = _packed_host_array(
            scene_id, "uint64", self._pixels, "scene_id", writable=True
        )
        timestamp = _packed_host_array(
            timestamp, "int64", self._pixels, "timestamp", writable=True
        )
        scene_ordinal = _packed_host_array(
            scene_ordinal,
            "uint64",
            self._pixels,
            "scene_ordinal",
            writable=True,
        )
        selected_key = _packed_host_array(
            selected_key,
            "float64",
            self._pixels,
            "selected_key",
            writable=True,
        )
        uncertainty_raster = _Raster()
        if uncertainty is not None:
            uncertainty_raster = _composite_raster(uncertainty, writable=True)
            if (
                uncertainty_raster.height,
                uncertainty_raster.width,
                uncertainty_raster.bands,
            ) != (
                self.tile[3],
                self.tile[2],
                self.plan._output_dimensions[2],
            ) or uncertainty.dtype != expected_dtype:
                raise ValueError(
                    "uncertainty shape or dtype does not match reducer output"
                )
        descriptor = _CompositeOutputV1()
        descriptor.abi_size = ct.sizeof(_CompositeOutputV1)
        descriptor.destination = destination
        descriptor.validity = _typed_pointer(validity, ct.c_uint8)
        descriptor.validity_bytes = validity.nbytes
        descriptor.status = _typed_pointer(status, ct.c_uint8)
        descriptor.status_bytes = status.nbytes
        descriptor.count = _typed_pointer(count, ct.c_uint64)
        descriptor.count_bytes = count.nbytes
        descriptor.scene_id = _typed_pointer(scene_id, ct.c_uint64)
        descriptor.scene_id_bytes = 0 if scene_id is None else scene_id.nbytes
        descriptor.timestamp = _typed_pointer(timestamp, ct.c_int64)
        descriptor.timestamp_bytes = 0 if timestamp is None else timestamp.nbytes
        descriptor.scene_ordinal = _typed_pointer(scene_ordinal, ct.c_uint64)
        descriptor.scene_ordinal_bytes = (
            0 if scene_ordinal is None else scene_ordinal.nbytes
        )
        descriptor.selected_key = _typed_pointer(selected_key, ct.c_double)
        descriptor.selected_key_bytes = (
            0 if selected_key is None else selected_key.nbytes
        )
        descriptor.uncertainty = uncertainty_raster
        error = _error()
        _check(
            _lib().cugeo_raster_composite_host_finalize(
                self._session, ct.byref(descriptor), ct.byref(error)
            ),
            error,
        )
        self._finalized = True
        return CompositeResult(
            data,
            validity,
            status,
            count,
            scene_id,
            timestamp,
            scene_ordinal,
            selected_key,
            uncertainty,
            self.receipt(),
        )

    def close(self) -> None:
        _HOST_SESSION_LIFECYCLE.close(
            self,
            _lib().cugeo_raster_composite_host_session_close_v1,
            _error,
            _check,
        )

    def __enter__(self) -> "CompositeHostSession":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self, _abort: Any = _abort_process) -> None:
        _HOST_SESSION_LIFECYCLE.finalize(self, _abort)

for _compatibility_class in (Reducer, CompositeResult, Composite, CompositeHostSession):
    _compatibility_class.__module__ = "cugeo.raster._core"
del _compatibility_class
