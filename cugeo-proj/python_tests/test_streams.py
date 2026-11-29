# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier stream admission; real CUDA cases require ordinary GPU admission."""

import ctypes as ct
import gc
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace
import unittest
import weakref

import numpy as np
import pytest

from cugeo import proj
from cugeo.proj._ffi.library import _lib
from cugeo.proj._streams import _stream_handle


class Protocol:
    def __init__(self, result):
        self.result = result

    def __cuda_stream__(self):
        return self.result

    @property
    def ptr(self):
        raise AssertionError("protocol must take precedence over ptr")

    def __bool__(self):
        raise AssertionError("stream selection must not test truthiness")


@pytest.mark.parametrize("handle", [0, 1, 2, 12345, ct.c_size_t(-1).value])
@pytest.mark.parametrize("form", [int, np.uint64, ct.c_void_p,
                                  lambda n: SimpleNamespace(ptr=n),
                                  lambda n: SimpleNamespace(ptr=ct.c_void_p(n)),
                                  lambda n: Protocol((0, n))])
def test_stream_handle_admission(handle, form):
    assert _stream_handle(form(handle)) == handle


BAD_STREAMS = [
    (True, TypeError), (False, TypeError), (np.bool_(False), TypeError),
    (-1, ValueError), (ct.c_size_t(-1).value + 1, ValueError),
    (1.5, TypeError), ("0", TypeError), (object(), TypeError),
    (SimpleNamespace(ptr=False), TypeError),
    (SimpleNamespace(ptr=-1), ValueError),
    (Protocol(None), TypeError), (Protocol([0, 0]), TypeError),
    (Protocol((0,)), TypeError), (Protocol((0, 0, 0)), TypeError),
    (Protocol((1, 0)), ValueError), (Protocol((True, 0)), ValueError),
    (Protocol((0.0, 0)), TypeError), (Protocol((0, False)), TypeError),
    (Protocol((0, -1)), ValueError), (Protocol((0, ct.c_size_t(-1).value + 1)), ValueError),
    (Protocol((0, ct.c_void_p())), TypeError),
    (SimpleNamespace(__cuda_stream__=None), TypeError),
]


def _case(kind):
    if kind == "projection":
        return proj.Transformer.from_crs(4326, 32631), (4326, 32631), ([3, 4, 3, np.nan], [0, 1, 0, 0])
    if kind == "route":
        return proj.Transformer.from_crs(4979, 4978), (4979, 4978), ([3, 4, 3, np.nan], [0, 1, 0, 0], [10, 20, 10, 0])
    if kind == "geocentric":
        return proj.GeocentricTransformer.from_crs(4979, 4978), (4979, 4978), ([3, 4, 3, np.nan], [0, 1, 0, 0], [10, 20, 10, 0])
    if kind == "frame":
        return proj.FrameTransformer.from_crs(2932, 32639), (2932, 32639), ([200000, 210000, 200000, np.nan], [400000, 410000, 400000, 0], [10, 20, 10, 0])
    return proj.HelmertTransformer.from_crs(4614, 4979), (4614, 4979), ([51, 51.5, 51, np.nan], [25, 25.5, 25, 0], [10, 20, 10, 0])


KINDS = ["projection", "route", "frame", "geocentric", "helmert"]


def _submit(transformer, inputs, **kwargs):
    if isinstance(transformer, proj.Transformer):
        return transformer.enqueue_device(*inputs, return_failures=True, **kwargs)
    return transformer.transform_device(*inputs, **kwargs)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("stream,error", BAD_STREAMS)
def test_invalid_stream_fails_before_cupy_or_device_work(kind, stream, error, monkeypatch):
    transformer, _, rows = _case(kind)
    try:
        monkeypatch.setitem(sys.modules, "cupy", None)
        with pytest.raises(error):
            _submit(transformer, tuple(np.asarray(v) for v in rows), stream=stream)
    finally:
        close = getattr(transformer, "close", None)
        if close is not None:
            close()


@pytest.fixture
def cp():
    runner = Path(__file__).resolve().parents[2] / "cugeo-geometry/tools/gpu_run"
    admitted = subprocess.run([sys.executable, str(runner), "--held"], capture_output=True)
    if admitted.returncode != 0:
        if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
            pytest.fail("real stream regressions require ordinary gpu_run admission")
        pytest.skip("real stream regressions require ordinary gpu_run admission")
    cp = pytest.importorskip("cupy")
    cp.cuda.Device().use()
    cp.cuda.runtime.free(0)
    return cp


def _canonical(handle):
    return 0 if handle in (0, 1) else handle


SYMBOLS = dict(zip(KINDS, [
    "cugeo_proj_enqueue", "cugeo_proj_route_enqueue",
    "cugeo_proj_frame_enqueue_3d", "cugeo_proj_geocentric_enqueue_v1",
    "cugeo_proj_helmert_enqueue_prepared_v1",
]))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("form", ["omitted", "none", "zero", "legacy", "ptds",
                                  "cupy", "integer", "protocol", "protocol-zero",
                                  "protocol-legacy", "protocol-ptds", "ptr", "ptr-ctypes", "ctypes"])
def test_real_selected_stream_staging_and_native_execution(cp, kind, form, monkeypatch):
    """asynchronous-cuda.md: staging and native enqueue use the selected stream."""
    import pyproj

    transformer, pair, rows = _case(kind)
    runtime = proj.CRS.from_epsg(4326).runtime_info()
    assert pyproj.__proj_version__ == runtime["proj_version"]
    source = pyproj.CRS(pair[0]).to_3d() if kind in ("frame", "helmert") else pair[0]
    target = pyproj.CRS(pair[1]).to_3d() if kind in ("frame", "helmert") else pair[1]
    oracle = pyproj.Transformer.from_crs(source, target, always_xy=True)
    expected = oracle.transform(*(np.asarray(v[:2], dtype=np.float64) for v in rows), errcheck=True)
    other = cp.cuda.Stream(non_blocking=True)
    selected = cp.cuda.Stream(non_blocking=True)
    argument = {
        "none": None, "zero": 0, "legacy": 1, "ptds": 2,
        "cupy": selected, "integer": selected.ptr,
        "protocol": Protocol((0, selected.ptr)),
        "protocol-zero": Protocol((0, 0)), "protocol-legacy": Protocol((0, 1)),
        "protocol-ptds": Protocol((0, 2)), "ptr-ctypes": SimpleNamespace(ptr=ct.c_void_p(selected.ptr)),
        "ptr": SimpleNamespace(ptr=selected.ptr), "ctypes": ct.c_void_p(selected.ptr),
    }.get(form)
    wanted = other.ptr if form in ("omitted", "none") else (
        0 if form in ("zero", "legacy", "protocol-zero", "protocol-legacy")
        else 2 if form in ("ptds", "protocol-ptds") else selected.ptr
    )
    # Inputs are ready on every selected stream before the call.
    inputs = tuple(cp.asarray(v, dtype=cp.float32) for v in rows)
    cp.cuda.get_current_stream().synchronize()
    staging = {}
    for name in ("asarray", "empty", "packbits", "zeros", "zeros_like"):
        real = getattr(cp, name)

        def observe(*args, _name=name, _real=real, **kwargs):
            staging.setdefault(_name, []).append(cp.cuda.get_current_stream().ptr)
            return _real(*args, **kwargs)

        monkeypatch.setattr(cp, name, observe)
    submitted = []
    library = _lib()
    real_enqueue = getattr(library, SYMBOLS[kind])

    def enqueue(*args):
        submitted.append(args[3])
        return real_enqueue(*args)

    monkeypatch.setattr(library, SYMBOLS[kind], enqueue)
    execution = None
    try:
        with other:
            kwargs = {} if form == "omitted" else {"stream": argument}
            execution = _submit(transformer, inputs, validity=[True, True, False, True], **kwargs)
            assert cp.cuda.get_current_stream().ptr == other.ptr
        output = execution.wait()
        assert submitted and all(_canonical(v) == wanted for v in submitted)
        for name in ("asarray", "empty", "packbits"):
            assert staging.get(name), name
        assert staging.get("zeros") or staging.get("zeros_like")
        assert all(_canonical(v) == wanted for values in staging.values() for v in values)
        actual = [cp.asnumpy(v) for v in output[:-1]]
        if kind == "helmert":
            geod = pyproj.Geod(ellps="WGS84")
            _, _, distance = geod.inv(expected[0], expected[1], actual[0][:2], actual[1][:2])
            assert np.max(np.abs(distance)) <= 1e-6
            np.testing.assert_allclose(actual[2][:2], expected[2], rtol=0, atol=1e-6)
        else:
            error = np.sqrt(sum((got[:2] - ref) ** 2 for got, ref in zip(actual, expected)))
            assert np.max(error) <= 1e-6
        np.testing.assert_array_equal(cp.asnumpy(output[-1]), [proj.RowStatus.OK, proj.RowStatus.OK,
                                                               proj.RowStatus.NULL_INPUT, proj.RowStatus.INVALID_INPUT])
        assert all(np.isnan(v[2:]).all() for v in actual)
    finally:
        if execution is not None:
            execution.close()
        close = getattr(transformer, "close", None)
        if close is not None:
            close()


class StreamOwner:
    def __init__(self, cp):
        self.stream = cp.cuda.Stream(non_blocking=True)

    def __cuda_stream__(self):
        return 0, self.stream.ptr


@pytest.mark.parametrize("kind", KINDS)
def test_supplied_stream_owner_survives_until_execution_release(cp, kind):
    """asynchronous-cuda.md: the execution retains the supplied stream owner."""
    transformer, _, rows = _case(kind)
    inputs = tuple(cp.asarray(v, dtype=cp.float32) for v in rows)
    cp.cuda.get_current_stream().synchronize()
    owner = StreamOwner(cp)
    retained = weakref.ref(owner)
    execution = _submit(transformer, inputs, stream=owner)
    del owner
    gc.collect()
    try:
        assert retained() is not None
        execution.wait()
    finally:
        execution.close()
        close = getattr(transformer, "close", None)
        if close is not None:
            close()
    gc.collect()
    assert retained() is None


@pytest.mark.parametrize("kind", KINDS)
def test_staging_failure_drains_with_owner_and_restores_current(cp, kind, monkeypatch):
    """asynchronous-cuda.md: adapter failures drain before staging owners drop."""
    transformer, _, rows = _case(kind)
    inputs = tuple(cp.asarray(v, dtype=cp.float32) for v in rows)
    cp.cuda.get_current_stream().synchronize()
    owner = StreamOwner(cp)
    retained = weakref.ref(owner)
    supplied = [owner]
    complete = cp.cuda.Event()
    current = cp.cuda.Stream(non_blocking=True)
    pool = cp.cuda.MemoryPool()
    drained = []
    external = cp.cuda.ExternalStream

    class ObservedStream:
        def __init__(self, handle):
            self.real = external(handle)

        def __enter__(self):
            return self.real.__enter__()

        def __exit__(self, *args):
            return self.real.__exit__(*args)

        def synchronize(self):
            assert retained() is not None
            self.real.synchronize()
            drained.append(complete.done)

    monkeypatch.setattr(cp.cuda, "ExternalStream", ObservedStream)

    def fail_status_allocation(nbytes):
        if nbytes == len(rows[0]):
            assert retained() is not None
            complete.record(retained().stream)
            raise MemoryError
        return pool.malloc(nbytes)

    del owner
    try:
        with current, cp.cuda.using_allocator(fail_status_allocation):
            with pytest.raises(MemoryError):
                _submit(transformer, inputs, stream=supplied.pop())
            assert cp.cuda.get_current_stream().ptr == current.ptr
        assert complete.done
        assert drained and all(drained)
    finally:
        close = getattr(transformer, "close", None)
        if close is not None:
            close()
    pool.free_all_blocks()


@pytest.mark.parametrize("kind", [*KINDS, "projection-ordinate", "helmert-native"])
def test_public_failure_preserves_caller_capture(cp, kind):
    """asynchronous-cuda.md: adapter errors preserve capture and exception type."""
    native_rejection = kind == "helmert-native"
    case_kind = (
        "helmert" if native_rejection
        else "projection" if kind == "projection-ordinate" else kind
    )
    transformer, _, rows = _case(case_kind)
    stream = cp.cuda.Stream(non_blocking=True)
    current = cp.cuda.Stream(non_blocking=True)
    with stream:
        inputs = tuple(cp.asarray(v, dtype=cp.float64) for v in rows)
        marker = cp.zeros(1, dtype=cp.int32)
        marker.fill(7)
    stream.synchronize()
    if native_rejection:
        warm = _submit(transformer, inputs, stream=stream)
        warm.close()
        del warm
        expected_error = proj.CaptureError
    else:
        inputs = (
            (*inputs, inputs[0]) if kind == "projection-ordinate"
            else (inputs[0].reshape(-1, 1), *inputs[1:])
        )
        expected_error = ValueError
    try:
        with current:
            stream.begin_capture()
            try:
                with stream:
                    marker.fill(9)
                with pytest.raises(expected_error):
                    _submit(transformer, inputs, stream=stream)
                assert cp.cuda.get_current_stream().ptr == current.ptr
            finally:
                graph = stream.end_capture()
        graph.launch(stream)
        stream.synchronize()
        np.testing.assert_array_equal(cp.asnumpy(marker), [9])
    finally:
        close = getattr(transformer, "close", None)
        if close is not None:
            close()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fault", ["synchronize", "capture-query"])
@pytest.mark.parametrize("handler", ["clear_frames", "assertRaises"])
def test_drain_failure_keeps_primary_error_and_staging_owners(cp, kind, fault, handler, monkeypatch):
    """asynchronous-cuda.md: failed cleanup retains staging and the primary error."""
    transformer, _, rows = _case(kind)
    inputs = tuple(cp.asarray(v, dtype=cp.float32) for v in rows)
    cp.cuda.get_current_stream().synchronize()
    owner = StreamOwner(cp)
    retained = weakref.ref(owner)
    supplied = [owner]
    complete = cp.cuda.Event()
    current = cp.cuda.Stream(non_blocking=True)
    staged = []
    pool = cp.cuda.MemoryPool()
    asarray = cp.asarray
    external = cp.cuda.ExternalStream

    class DrainError(Exception):
        pass

    class FailedDrainStream:
        def __init__(self, handle):
            self.real = external(handle)

        def __enter__(self):
            return self.real.__enter__()

        def __exit__(self, *args):
            return self.real.__exit__(*args)

        def synchronize(self):
            raise DrainError

    def observe_staging(*args, **kwargs):
        value = asarray(*args, **kwargs)
        staged.append(weakref.ref(value))
        return value

    def fail_status_allocation(nbytes):
        if nbytes == len(rows[0]):
            complete.record(retained().stream)
            raise MemoryError
        return pool.malloc(nbytes)

    def fail_capture_query(_stream):
        raise DrainError

    monkeypatch.setattr(cp, "asarray", observe_staging)
    if fault == "synchronize":
        monkeypatch.setattr(cp.cuda, "ExternalStream", FailedDrainStream)
    else:
        monkeypatch.setattr(cp.cuda.runtime, "streamIsCapturing", fail_capture_query)
    del owner
    try:
        catcher = (
            pytest.raises(MemoryError) if handler == "clear_frames"
            else unittest.TestCase().assertRaises(MemoryError)
        )
        with current, cp.cuda.using_allocator(fail_status_allocation):
            with catcher as primary:
                _submit(transformer, inputs, stream=supplied.pop())
            assert cp.cuda.get_current_stream().ptr == current.ptr
        if handler == "clear_frames":
            traceback.clear_frames(primary.value.__traceback__)
            primary.value.__traceback__ = None
        del primary, catcher
        gc.collect()
        assert retained() is not None
        assert staged and all(value() is not None for value in staged)
        retained().stream.synchronize()
        assert complete.done
        gc.collect()
        assert all(value() is not None for value in staged)
    finally:
        close = getattr(transformer, "close", None)
        if close is not None:
            close()


@pytest.mark.parametrize("kind", KINDS)
def test_capture_rejection_before_staging_releases_inputs_and_stream(kind, monkeypatch):
    """Execution lifetime: validation alone borrows neither inputs nor the stream."""
    from contextlib import nullcontext

    class Owner:
        ptr = 123

    transformer, _, rows = _case(kind)
    inputs = tuple(Owner() for _ in rows)
    owner = Owner()
    retained = [weakref.ref(v) for v in (*inputs, owner)]

    def unexpected_capture_query(_ptr):
        raise AssertionError("validation must not inspect CUDA completion")

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        ndarray=np.ndarray,
        cuda=SimpleNamespace(ExternalStream=lambda _ptr: nullcontext(),
                             runtime=SimpleNamespace(streamIsCapturing=unexpected_capture_query)),
    ))
    try:
        with pytest.raises(TypeError) as rejected:
            _submit(transformer, inputs, stream=owner)
        del rejected, inputs, owner
        gc.collect()
        assert all(value() is None for value in retained)
    finally:
        close = getattr(transformer, "close", None)
        if close is not None:
            close()


@pytest.mark.parametrize("fault", ["capture", "capture_query", "synchronize"])
def test_unknown_staging_completion_retains_traceback_owners(fault, monkeypatch):
    """Execution lifetime: unknown completion keeps potentially staged owners alive."""
    from contextlib import nullcontext
    from cugeo.proj import _streams

    class Owner:
        ptr = 123

    class FailedScope(nullcontext):
        def synchronize(self):
            raise RuntimeError("completion unknown")

    def capture_query(_ptr):
        if fault == "capture_query":
            raise RuntimeError("capture state unknown")
        return fault == "capture"

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(ExternalStream=lambda _ptr: FailedScope(),
                             runtime=SimpleNamespace(streamIsCapturing=capture_query)),
    ))
    references = []

    @_streams._device_stream
    def submit(value, *, stream):
        with stream:
            staged = Owner()
            references.append(weakref.ref(staged))
            raise MemoryError

    value, owner = Owner(), Owner()
    references.extend([weakref.ref(value), weakref.ref(owner)])
    baseline = len(_streams._ABANDONED_STAGING)
    try:
        with pytest.raises(MemoryError) as failed:
            submit(value, stream=owner)
        traceback.clear_frames(failed.value.__traceback__)
        failed.value.__traceback__ = None
        del failed, value, owner
        gc.collect()
        assert all(value() is not None for value in references)
    finally:
        # The host probe submitted no work; its simulated owners can be released.
        del _streams._ABANDONED_STAGING[baseline:]


@pytest.mark.parametrize("failed_entry", [1, 2])
@pytest.mark.parametrize("completion", ["drained", "capture", "capture_query", "synchronize"])
def test_stream_scope_entry_failure_ownership(failed_entry, completion, monkeypatch):
    """Only successful scope entry admits staging; later failures retain that history."""
    from cugeo.proj import _streams

    class Owner:
        ptr = 123

    class EntryError(Exception):
        pass

    class Scope:
        entries = 0

        def __enter__(self):
            self.entries += 1
            if self.entries == failed_entry:
                raise EntryError
            return self

        def __exit__(self, *_args):
            pass

        def synchronize(self):
            synchronized.append(True)
            if completion == "synchronize":
                raise RuntimeError

    def capture_query(_ptr):
        queried.append(True)
        if completion == "capture_query":
            raise RuntimeError
        return completion == "capture"

    scope = Scope()
    queried, synchronized, references = [], [], []
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(ExternalStream=lambda _ptr: scope,
                             runtime=SimpleNamespace(streamIsCapturing=capture_query)),
    ))

    @_streams._device_stream
    def submit(value, *, stream):
        with stream as entered:
            assert entered is scope
            staged = Owner()
            references.append(weakref.ref(staged))
        with stream:
            pytest.fail("failed scope entry must prevent staging")

    value, owner = Owner(), Owner()
    references.extend([weakref.ref(value), weakref.ref(owner)])
    baseline = len(_streams._ABANDONED_STAGING)
    try:
        with pytest.raises(EntryError) as failed:
            submit(value, stream=owner)
        traceback.clear_frames(failed.value.__traceback__)
        failed.value.__traceback__ = None
        del failed, value, owner
        gc.collect()
        if failed_entry == 1:
            assert not queried and not synchronized
        else:
            assert queried
            assert bool(synchronized) == (completion in ("drained", "synchronize"))
        retained = failed_entry == 2 and completion != "drained"
        assert all((value() is not None) == retained for value in references)
        assert bool(_streams._ABANDONED_STAGING[baseline:]) == retained
    finally:
        del _streams._ABANDONED_STAGING[baseline:]


@pytest.mark.parametrize("kind", KINDS)
def test_real_first_scope_entry_failure_releases_inputs(cp, kind, monkeypatch):
    """A public adapter's first scope failure neither waits nor retains unstaged owners."""
    from cugeo.proj import _streams

    class EntryError(Exception):
        pass

    class FailedScope:
        def __init__(self, _handle):
            pass

        def __enter__(self):
            raise EntryError

        def __exit__(self, *_args):
            pass

        def synchronize(self):
            synchronized.append(True)
            raise RuntimeError

    def capture_query(_ptr):
        queried.append(True)
        raise RuntimeError

    transformer, _, rows = _case(kind)
    owner = StreamOwner(cp)
    with owner.stream:
        inputs = tuple(cp.asarray(v, dtype=cp.float64) for v in rows)
    owner.stream.synchronize()
    references = [weakref.ref(v) for v in (*inputs, owner)]
    queried, synchronized = [], []
    monkeypatch.setattr(cp.cuda, "ExternalStream", FailedScope)
    monkeypatch.setattr(cp.cuda.runtime, "streamIsCapturing", capture_query)
    baseline = len(_streams._ABANDONED_STAGING)
    try:
        with pytest.raises(EntryError) as failed:
            _submit(transformer, inputs, stream=owner)
        traceback.clear_frames(failed.value.__traceback__)
        failed.value.__traceback__ = None
        del failed, inputs, owner
        gc.collect()
        assert not queried and not synchronized
        assert not _streams._ABANDONED_STAGING[baseline:]
        assert all(value() is None for value in references)
    finally:
        close = getattr(transformer, "close", None)
        if close is not None:
            close()
        del _streams._ABANDONED_STAGING[baseline:]
