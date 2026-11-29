# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier handle lifetimes; device probes require GPU admission."""

from collections import Counter
from contextlib import nullcontext
import copy
import ctypes as ct
import gc
import pickle
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from cugeo import proj
from cugeo.proj import _projection, _route, device_resource, frame, geocentric
from cugeo.proj._ffi.buffers import _host_buffer, _status
from cugeo.proj._ffi.library import _lib
from test_streams import _case, _submit, cp


OPERATIONS = {
    "projection": ("cugeo_proj", "", "workspace_create_for_count", "enqueue"),
    "route": ("cugeo_proj_route", "", "workspace_create", "enqueue"),
    "frame": ("cugeo_proj_frame", "", "workspace_create_for_count", "enqueue_3d"),
    "geocentric": ("cugeo_proj_geocentric", "_v1", "workspace_create_for_count", "enqueue"),
}


class _HostStream(nullcontext):
    def synchronize(self):
        pass


@pytest.fixture
def fake_device(monkeypatch):
    """Keep host plans real; replace CUDA allocation and FFI boundaries."""
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        ndarray=np.ndarray, float64=np.float64, uint8=np.uint8,
        asarray=np.asarray, empty=np.empty, iscomplexobj=np.iscomplexobj,
        cuda=SimpleNamespace(ExternalStream=lambda _ptr: _HostStream(),
                             runtime=SimpleNamespace(streamIsCapturing=lambda _ptr: 0)),
    ))
    for module in (_projection, _route, frame, geocentric):
        monkeypatch.setattr(module, "_current_cuda_context", lambda: 1)
        monkeypatch.setattr(module, "_device_buffer", _host_buffer)
        monkeypatch.setattr(module, "_device_status", _status)

    def create(*args):
        args[-2]._obj.value = 1
        return 0

    def explain(*args):
        payload = b'{"prepared":true}\0'
        args[-2]._obj.value = len(payload)
        if args[-4] is not None:
            ct.memmove(args[-4], payload, len(payload))
        return 0

    library = _lib()
    for prefix, suffix, workspace, enqueue in OPERATIONS.values():
        for name in ("prepare_cuda", workspace, enqueue):
            ending = "" if name == "prepare_cuda" else suffix
            monkeypatch.setattr(library, f"{prefix}_{name}{ending}", create)
        for name in ("workspace_release", "prepared_release", "execution_release", "execution_wait"):
            monkeypatch.setattr(library, f"{prefix}_{name}{suffix}", lambda *_args: 0)
    for _, method, symbol in EXPLAINS:
        if method == "prepared_explain":
            monkeypatch.setattr(library, symbol, explain)


@pytest.mark.parametrize("kind", OPERATIONS)
@pytest.mark.parametrize("stage", ["prepare", "workspace", "enqueue"])
@pytest.mark.parametrize("fail", [False, True])
def test_close_cannot_release_handles_during_submission(kind, stage, fail, monkeypatch, fake_device):
    """Execution lifetime: native resources survive until submission transfers ownership."""
    transformer, _, rows = _case(kind)
    library = _lib()
    entered, resume, released = (threading.Event() for _ in range(3))
    prefix, suffix, workspace, enqueue = OPERATIONS[kind]

    def native_call(phase):
        def call(*args):
            if phase == stage:
                entered.set()
                if not resume.wait(10):
                    raise TimeoutError("host probe did not resume native call")
                if fail:
                    return 1
            args[-2]._obj.value = 1
            return 0
        return call

    def release(*_args):
        released.set()
        return 0

    for name, phase in (("prepare_cuda", "prepare"), (workspace, "workspace"), (enqueue, "enqueue")):
        ending = "" if phase == "prepare" else suffix
        monkeypatch.setattr(library, f"{prefix}_{name}{ending}", native_call(phase))
    for name in ("workspace_release", "prepared_release", "execution_release"):
        monkeypatch.setattr(library, f"{prefix}_{name}{suffix}", release)
    monkeypatch.setattr(library, f"{prefix}_execution_wait{suffix}", lambda *_args: 0)
    results, errors = [], []

    def submit():
        try:
            results.append(_submit(transformer, tuple(np.asarray(v) for v in rows), stream=123))
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=submit)
    thread.start()
    try:
        assert entered.wait(10), errors
        assert transformer.explain()
        with pytest.raises(RuntimeError):
            transformer.close()
        assert not released.is_set()
    finally:
        resume.set()
        thread.join(10)
        assert not thread.is_alive()
        try:
            for result in results:
                try:
                    with pytest.raises(RuntimeError):
                        transformer.close()
                finally:
                    result.close()
        finally:
            transformer.close()
    if fail:
        assert len(errors) == 1 and isinstance(errors[0], proj.InvalidArgumentError)
        assert not results
    else:
        assert not errors
        assert results


@pytest.mark.parametrize("kind", ["projection", "route"])
def test_shared_host_transforms_overlap_and_keep_plan_alive(kind, monkeypatch):
    """docs/concurrency.md: shared plans accept overlapping host transforms and explain."""
    from concurrent.futures import ThreadPoolExecutor
    from test_geocentric_tools import _runtime_transform

    transformer, pair, rows = _case(kind)
    inputs = tuple(np.tile(np.asarray(v, dtype=np.float64), 8192) for v in rows)
    valid = np.tile([True, True, False, True], 8192)
    expected_status = np.tile([proj.RowStatus.OK, proj.RowStatus.OK,
                               proj.RowStatus.NULL_INPUT, proj.RowStatus.INVALID_INPUT], 8192)
    good = expected_status == proj.RowStatus.OK
    expected = _runtime_transform(*pair, *(v[good] for v in inputs))
    library = _lib()
    native_name = "cugeo_proj_transform_host" if kind == "projection" else "cugeo_proj_host_transform_3d"
    release_name = "cugeo_proj_plan_release" if kind == "projection" else "cugeo_proj_host_transform_release"
    native, release = getattr(library, native_name), getattr(library, release_name)
    entered = threading.Barrier(5, timeout=20)
    resume, released = threading.Event(), threading.Event()
    seen, seen_lock = set(), threading.Lock()

    def transform(*args):
        with seen_lock:
            first = threading.get_ident() not in seen
            seen.add(threading.get_ident())
        if first:
            entered.wait()
            if not resume.wait(20):
                raise TimeoutError("host transform probe did not resume")
        if released.is_set():
            raise AssertionError("plan released before host transform returned")
        return native(*args)

    def close(*args):
        released.set()
        return release(*args)

    monkeypatch.setattr(library, native_name, transform)
    monkeypatch.setattr(library, release_name, close)

    def worker():
        return [transformer.transform(*inputs, validity=valid, return_status=True)
                for _ in range(2)]

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker) for _ in range(4)]
            try:
                entered.wait()
                assert transformer.explain()
                with pytest.raises(RuntimeError):
                    transformer.close()
                assert not released.is_set()
            finally:
                resume.set()
            outputs = [result for future in futures for result in future.result(timeout=30)]
        for output in outputs:
            np.testing.assert_array_equal(output[-1], expected_status)
            error = np.sqrt(sum((value[good] - reference) ** 2
                                for value, reference in zip(output[:-1], expected)))
            assert (error <= 1e-6).all()
            assert all(np.isnan(value[~good]).all() for value in output[:-1])
    finally:
        transformer.close()


def _mixed_plan_reads_and_submission(kind, held, monkeypatch, device=None):
    from concurrent.futures import ThreadPoolExecutor
    from test_geocentric_tools import _runtime_transform

    transformer, pair, rows = _case(kind)
    host_inputs = tuple(np.asarray(v, dtype=np.float64) for v in rows)
    expected = _runtime_transform(*pair, *(v[:3] for v in host_inputs))
    prefix, suffix, _, enqueue = OPERATIONS[kind]
    symbol = {
        "host": "cugeo_proj_transform_host" if kind == "projection" else "cugeo_proj_host_transform_3d",
        "explain": "cugeo_proj_plan_explain" if kind == "projection" else "cugeo_proj_resolution_explain",
        "prepare": f"{prefix}_prepare_cuda",
        "enqueue": f"{prefix}_{enqueue}{suffix}",
    }[held]
    library = _lib()
    native = getattr(library, symbol)
    release_symbol = "cugeo_proj_plan_release" if kind == "projection" else "cugeo_proj_host_transform_release"
    native_release = getattr(library, release_symbol)
    entered, resume, released = (threading.Event() for _ in range(3))
    executions = []
    stream = 123
    inputs = host_inputs
    device_id = None
    if device is not None:
        device_id = device.cuda.Device().id
        stream = device.cuda.Stream(non_blocking=True)
        with stream:
            inputs = tuple(device.asarray(v) for v in host_inputs)

    def block(*args):
        entered.set()
        if not resume.wait(10):
            raise TimeoutError("mixed host/device probe did not resume")
        assert not released.is_set(), "native plan released during a borrow"
        return native(*args)

    def release(*args):
        released.set()
        return native_release(*args)

    def submit():
        value = _submit(transformer, inputs, stream=stream)
        executions.append(value)
        return value

    def worker():
        if device is not None:
            device.cuda.Device(device_id).use()
            device.cuda.runtime.free(0)
        if held == "host":
            return transformer.transform(*host_inputs, return_status=True)
        if held == "explain":
            return transformer.explain()
        return submit()

    def check(output):
        np.testing.assert_array_equal(output[-1], [
            proj.RowStatus.OK, proj.RowStatus.OK,
            proj.RowStatus.OK, proj.RowStatus.INVALID_INPUT,
        ])
        error = np.sqrt(sum((value[:3] - reference) ** 2
                            for value, reference in zip(output[:-1], expected)))
        assert (error <= 1e-6).all()
        assert all(np.isnan(value[3:]).all() for value in output[:-1])

    monkeypatch.setattr(library, symbol, block)
    monkeypatch.setattr(library, release_symbol, release)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker)
            try:
                assert entered.wait(10)
                if held in ("host", "explain"):
                    assert transformer.prepared_explain()
                    submit()
                else:
                    check(transformer.transform(*host_inputs, return_status=True))
                    assert transformer.explain()
                with pytest.raises(RuntimeError):
                    transformer.close()
                assert not released.is_set()
            finally:
                resume.set()
            result = future.result(timeout=10)
        if held == "host":
            check(result)
        elif held == "explain":
            assert result
            check(transformer.transform(*host_inputs, return_status=True))
        if device is not None:
            for value in executions:
                check(tuple(device.asnumpy(v) for v in value.wait()))
    finally:
        resume.set()
        for value in executions:
            value.close()
        transformer.close()


@pytest.mark.parametrize("kind", ["projection", "route"])
@pytest.mark.parametrize("held", ["host", "explain", "prepare", "enqueue"])
def test_mixed_plan_reads_and_submission(kind, held, monkeypatch, fake_device):
    """Concurrent plan readers and device submission share lifetime, not mutable state."""
    _mixed_plan_reads_and_submission(kind, held, monkeypatch)


@pytest.mark.parametrize("kind", ["projection", "route"])
@pytest.mark.parametrize("held", ["host", "explain", "prepare", "enqueue"])
def test_real_mixed_plan_reads_and_submission(cp, kind, held, monkeypatch):
    """Concurrent host reads and real CUDA preparation/enqueue preserve both results."""
    _mixed_plan_reads_and_submission(kind, held, monkeypatch, cp)


EXPLAINS = [
    ("projection", "explain", "cugeo_proj_plan_explain"),
    ("route", "explain", "cugeo_proj_resolution_explain"),
    ("frame", "explain", "cugeo_proj_frame_plan_explain"),
    ("projection", "prepared_explain", "cugeo_proj_prepared_explain"),
    ("route", "prepared_explain", "cugeo_proj_route_explain"),
    ("geocentric", "prepared_explain", "cugeo_proj_geocentric_prepared_explain_v1"),
]


@pytest.mark.parametrize("kind,method,symbol", EXPLAINS)
def test_explain_borrows_overlap_and_exclude_close(kind, method, symbol, monkeypatch):
    """Native handle lifetime: concurrent metadata readers retain borrowed handles."""
    from concurrent.futures import ThreadPoolExecutor
    import ctypes as ct

    transformer, _, _ = _case(kind)
    owner = transformer._backend if isinstance(transformer, proj.Transformer) else transformer
    owner._prepared = ct.c_void_p(1)
    owner._workspace = ct.c_void_p(2)
    prefix, suffix, _, _ = OPERATIONS[kind]
    library = _lib()
    entered = threading.Barrier(3, timeout=10)
    resume, released = threading.Event(), threading.Event()
    payload = b'{"borrowed":true}\0'

    def explain(*args):
        if args[-4] is None:
            entered.wait()
            if not resume.wait(10):
                raise TimeoutError("explain probe did not resume")
        args[-2]._obj.value = len(payload)
        if args[-4] is not None:
            ct.memmove(args[-4], payload, len(payload))
        return 0

    def release(*_args):
        released.set()
        return 0

    monkeypatch.setattr(library, symbol, explain)
    for name in ("prepared_release", "workspace_release"):
        monkeypatch.setattr(library, f"{prefix}_{name}{suffix}", release)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(getattr(transformer, method)) for _ in range(2)]
            try:
                entered.wait()
                with pytest.raises(RuntimeError):
                    transformer.close()
                assert not released.is_set()
            finally:
                resume.set()
            assert all(future.result(timeout=10)["borrowed"] for future in futures)
    finally:
        transformer.close()


@pytest.mark.parametrize("kind", ["projection", "route", "geocentric"])
@pytest.mark.parametrize("fail", [False, True])
def test_prepared_explain_initialization_and_read_handoff(kind, fail, monkeypatch):
    """Prepared inspection retains ownership through initialization, reading and failure."""
    from concurrent.futures import ThreadPoolExecutor
    import ctypes as ct

    transformer, _, _ = _case(kind)
    prefix, suffix, _, _ = OPERATIONS[kind]
    symbol = next(symbol for k, method, symbol in EXPLAINS
                  if k == kind and method == "prepared_explain")
    library = _lib()
    preparing, resume_prepare = threading.Event(), threading.Event()
    reading = threading.Event()
    readers = threading.Barrier(3, timeout=10)
    resume_read = threading.Event()
    payload = b'{"borrowed":true}\0'

    def prepare(*args):
        preparing.set()
        if not resume_prepare.wait(10):
            raise TimeoutError("preparation probe did not resume")
        if fail:
            return 1
        args[-2]._obj.value = 1
        return 0

    def explain(*args):
        if args[-4] is None:
            reading.set()
            readers.wait()
            if not resume_read.wait(10):
                raise TimeoutError("prepared read probe did not resume")
        args[-2]._obj.value = len(payload)
        if args[-4] is not None:
            ct.memmove(args[-4], payload, len(payload))
        return 0

    for module in (_projection, _route, geocentric):
        monkeypatch.setattr(module, "_current_cuda_context", lambda: 1)
    monkeypatch.setattr(library, f"{prefix}_prepare_cuda", prepare)
    monkeypatch.setattr(library, symbol, explain)
    monkeypatch.setattr(library, f"{prefix}_prepared_release{suffix}", lambda *_args: 0)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(transformer.prepared_explain)
            try:
                assert preparing.wait(10)
                with pytest.raises(RuntimeError):
                    transformer.close()
                resume_prepare.set()
                if fail:
                    with pytest.raises(proj.InvalidArgumentError):
                        first.result(timeout=10)
                else:
                    assert reading.wait(10)
                    second = pool.submit(transformer.prepared_explain)
                    readers.wait()
                    with pytest.raises(RuntimeError):
                        transformer.close()
                    resume_read.set()
                    assert first.result(timeout=10)["borrowed"]
                    assert second.result(timeout=10)["borrowed"]
            finally:
                resume_prepare.set()
                resume_read.set()
    finally:
        transformer.close()


@pytest.mark.parametrize("kind", ["projection", "route", "frame", "geocentric", "helmert"])
def test_real_execution_query_during_wait_retains_native_owners(cp, kind, monkeypatch):
    """Asynchronous lifetime: query and prepared inspection share a waiting execution."""
    from concurrent.futures import ThreadPoolExecutor
    import pyproj

    transformer, pair, rows = _case(kind)
    runtime = proj.CRS.from_epsg(4326).runtime_info()
    assert pyproj.__proj_version__ == runtime["proj_version"]
    source = pyproj.CRS(pair[0]).to_3d() if kind in ("frame", "helmert") else pair[0]
    target = pyproj.CRS(pair[1]).to_3d() if kind in ("frame", "helmert") else pair[1]
    oracle = pyproj.Transformer.from_crs(source, target, always_xy=True)
    expected = oracle.transform(*(np.asarray(v[:2]) for v in rows), errcheck=True)
    prepared_explain = getattr(transformer, "prepared_explain", None)
    close = getattr(transformer, "close", None)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        inputs = tuple(cp.asarray(v, dtype=cp.float32) for v in rows)
    library = _lib()
    wait_symbol = {
        "projection": "cugeo_proj_execution_wait",
        "route": "cugeo_proj_route_execution_wait",
        "frame": "cugeo_proj_frame_execution_wait",
        "geocentric": "cugeo_proj_geocentric_execution_wait_v1",
        "helmert": "cugeo_proj_helmert_execution_wait_v1",
    }[kind]
    native_wait = getattr(library, wait_symbol)
    entered, resume = threading.Event(), threading.Event()
    device = cp.cuda.Device().id
    value = None

    def wait(*args):
        entered.set()
        if not resume.wait(20):
            raise TimeoutError("device wait probe did not resume")
        return native_wait(*args)

    def worker():
        cp.cuda.Device(device).use()
        cp.cuda.runtime.free(0)
        return value.wait()

    try:
        if prepared_explain is not None:
            assert prepared_explain()
        value = _submit(transformer, inputs, validity=[True, True, False, True], stream=stream)
        monkeypatch.setattr(library, wait_symbol, wait)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker)
            try:
                assert entered.wait(20)
                assert isinstance(value.query(), bool)
                if prepared_explain is not None:
                    assert prepared_explain()
                with pytest.raises(RuntimeError):
                    value.close()
                if close is not None:
                    with pytest.raises(RuntimeError):
                        close()
            finally:
                resume.set()
            output = future.result(timeout=20)
        actual = [cp.asnumpy(v) for v in output[:-1]]
        np.testing.assert_array_equal(cp.asnumpy(output[-1]), [
            proj.RowStatus.OK, proj.RowStatus.OK,
            proj.RowStatus.NULL_INPUT, proj.RowStatus.INVALID_INPUT,
        ])
        if kind == "helmert":
            _, _, distance = pyproj.Geod(ellps="WGS84").inv(
                expected[0], expected[1], actual[0][:2], actual[1][:2]
            )
            assert (np.abs(distance) <= 1e-6).all()
        elif kind in ("route", "geocentric"):
            error = np.sqrt(sum((v[:2] - reference) ** 2
                                for v, reference in zip(actual, expected)))
            assert (error <= 1e-6).all()
        else:
            assert (np.hypot(actual[0][:2] - expected[0],
                             actual[1][:2] - expected[1]) <= 1e-6).all()
        if kind in ("frame", "helmert"):
            np.testing.assert_allclose(actual[2][:2], expected[2], rtol=0, atol=1e-6)
        assert all(np.isnan(v[2:]).all() for v in actual)
    finally:
        resume.set()
        if value is not None:
            value.close()
        if close is not None:
            close()


@pytest.mark.parametrize("kind", ["projection", "route"])
def test_real_native_workspace_stays_busy_after_wait(cp, kind):
    """Asynchronous lifetime: wait/query preserve the workspace lease until release."""
    transformer, _, rows = _case(kind)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        inputs = tuple(cp.asarray(v, dtype=cp.float64) for v in rows)
    first = second = None
    try:
        first = _submit(transformer, inputs, stream=stream)
        first.wait()
        assert first.query()
        with pytest.raises(proj.WorkspaceBusyError):
            _submit(transformer, inputs, stream=stream)
        with pytest.raises(RuntimeError):
            transformer.close()
        first.close()
        second = _submit(transformer, inputs, stream=stream)
        second.wait()
    finally:
        if first is not None:
            first.close()
        if second is not None:
            second.close()
        transformer.close()


@pytest.mark.parametrize("kind", ["projection", "route"])
@pytest.mark.parametrize("stage", [None, "prepare", "workspace"])
def test_real_concurrent_submissions_report_workspace_busy(cp, kind, stage, monkeypatch):
    """Preparation/workspace mutation serialize; one workspace admits one execution."""
    from concurrent.futures import ThreadPoolExecutor
    from test_geocentric_tools import _runtime_transform

    transformer, pair, rows = _case(kind)
    expected = _runtime_transform(*pair, *(np.asarray(v[:3]) for v in rows))
    stream = cp.cuda.Stream(non_blocking=True)
    device_id = cp.cuda.Device().id
    with stream:
        inputs = tuple(cp.asarray(v, dtype=cp.float64) for v in rows)
    entered = threading.Barrier(3, timeout=10)
    native_entered, resume = threading.Event(), threading.Event()
    native_users = threading.Lock()
    in_native = False
    executions = []

    if stage is not None:
        guard = transformer._backend._native_handles.submission

        class ObservedGuard:
            def __enter__(self):
                # Contention releases the native gate without a scheduling assumption.
                if guard.locked():
                    resume.set()
                return guard.__enter__()

            def __exit__(self, *args):
                return guard.__exit__(*args)

        prefix, suffix, workspace, _ = OPERATIONS[kind]
        symbol = f"{prefix}_prepare_cuda" if stage == "prepare" else f"{prefix}_{workspace}{suffix}"
        native = getattr(_lib(), symbol)

        def native_entry(*args):
            nonlocal in_native
            with native_users:
                if in_native:
                    resume.set()
                    raise AssertionError("concurrent native preparation/workspace mutation")
                in_native = True
            try:
                native_entered.set()
                if not resume.wait(10):
                    raise TimeoutError("competing submission did not reach the native gate")
                return native(*args)
            finally:
                with native_users:
                    in_native = False

        monkeypatch.setattr(transformer._backend._native_handles, "submission", ObservedGuard())
        monkeypatch.setattr(_lib(), symbol, native_entry)

    def submit():
        cp.cuda.Device(device_id).use()
        cp.cuda.runtime.free(0)
        if stage is None:
            entered.wait()
        try:
            value = _submit(transformer, inputs, stream=stream)
        except proj.WorkspaceBusyError:
            return False
        executions.append(value)
        return True

    try:
        if stage is None:
            warmup = _submit(transformer, inputs, stream=stream)
            try:
                warmup.wait()
            finally:
                warmup.close()
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                futures = [pool.submit(submit)]
                if stage is not None:
                    assert native_entered.wait(10)
                    assert transformer.explain()
                    with pytest.raises(RuntimeError):
                        transformer.close()
                futures.append(pool.submit(submit))
                if stage is None:
                    entered.wait()
                assert sorted(future.result(timeout=10) for future in futures) == [False, True]
            finally:
                resume.set()
        for value in executions:
            output = tuple(cp.asnumpy(v) for v in value.wait())
            np.testing.assert_array_equal(output[-1], [
                proj.RowStatus.OK, proj.RowStatus.OK,
                proj.RowStatus.OK, proj.RowStatus.INVALID_INPUT,
            ])
            error = np.sqrt(sum((v[:3] - reference) ** 2
                                for v, reference in zip(output[:-1], expected)))
            assert (error <= 1e-6).all()
            assert all(np.isnan(v[3:]).all() for v in output[:-1])
    finally:
        resume.set()
        for value in executions:
            value.close()
        transformer.close()


COPIES = {"copy": copy.copy, "deepcopy": copy.deepcopy, "pickle": pickle.dumps}
PLAN_RELEASES = {
    "projection": ("cugeo_proj_resolution_release", "cugeo_proj_plan_release"),
    "route": ("cugeo_proj_resolution_release", "cugeo_proj_host_transform_release"),
    "frame": ("cugeo_proj_frame_plan_release",),
    "geocentric": (),
}


def _count_releases(monkeypatch, symbols):
    library, released = _lib(), Counter()
    for symbol in symbols:
        def release(*args, _symbol=symbol, _native=getattr(library, symbol)):
            released[_symbol] += 1
            return _native(*args)
        monkeypatch.setattr(library, symbol, release)
    return released


@pytest.mark.parametrize("operation", COPIES.values(), ids=COPIES)
@pytest.mark.parametrize("kind", OPERATIONS)
def test_transformer_and_execution_refuse_copies(kind, operation, monkeypatch, fake_device):
    """Native ownership: a copy or pickle of a transformer or execution raises
    TypeError; the original stays usable and releases each handle once."""
    prefix, suffix, _, _ = OPERATIONS[kind]
    symbols = (*PLAN_RELEASES[kind], *(f"{prefix}_{name}{suffix}" for name in
               ("prepared_release", "workspace_release", "execution_release")))
    released = _count_releases(monkeypatch, symbols)
    transformer, _, rows = _case(kind)
    with pytest.raises(TypeError):
        operation(transformer)
    execution = _submit(transformer, tuple(np.asarray(v) for v in rows), stream=123)
    with pytest.raises(TypeError):
        operation(execution)
    assert len(execution.wait()) == len(rows) + 1
    execution.close()
    transformer.close()
    del transformer, execution
    gc.collect()
    assert released == Counter(symbols)


def _fake_device_resource(monkeypatch):
    """Without CUDA the native create cannot run; keep the Python owner real."""
    library, keys = _lib(), []

    def create(options, *args):
        keys.append(options._obj.owner)
        args[-2]._obj.value = 1
        return 0

    monkeypatch.setattr(library, "cugeo_proj_device_resource_create", create)
    monkeypatch.setattr(library, "cugeo_proj_device_resource_release",
                        lambda _handle: device_resource._release(keys.pop()))
    monkeypatch.setattr(device_resource, "_current_cuda_context", lambda: 1)


def _prepare_with(resource):
    with proj.Transformer.from_crs(4326, 32631, device_resource=resource) as transformer:
        return transformer.prepared_explain()


OWNERS = {
    "crs": ("cugeo_proj_crs_release", lambda: proj.CRS.from_epsg(4326),
            lambda crs: crs.to_wkt()),
    "resolution": ("cugeo_proj_resolution_release",
                   lambda: proj.Resolution.resolve(4326, 32631),
                   lambda resolution: resolution.explain()),
    "device_resource": ("cugeo_proj_device_resource_release",
                        lambda: proj.DeviceResource(lambda *_: 0, lambda *_: None, stream=123),
                        _prepare_with),
}


@pytest.mark.parametrize("operation", COPIES.values(), ids=COPIES)
@pytest.mark.parametrize("kind", OWNERS)
def test_handle_owners_refuse_copies(kind, operation, monkeypatch, fake_device):
    """Native ownership: a copy or pickle of a CRS, resolution or device
    resource raises TypeError; the original stays usable and releases once."""
    symbol, create, use = OWNERS[kind]
    if kind == "device_resource":
        _fake_device_resource(monkeypatch)
    released = _count_releases(monkeypatch, [symbol])
    owner = create()
    with pytest.raises(TypeError):
        operation(owner)
    assert use(owner)
    getattr(owner, "close", lambda: None)()
    del owner
    gc.collect()
    assert released == Counter([symbol])
