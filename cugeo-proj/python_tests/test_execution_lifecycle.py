# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import ctypes as ct
import gc
import pickle
import weakref
from unittest import mock

import pytest

from cugeo.proj import execution


class _Owner:
    pass


class _Transformer:
    def __init__(self):
        self._native_handles = execution._NativeHandles()


class _HelmertLibrary:
    def __init__(self):
        self.calls = []
        self.fail_release = False

    def cugeo_proj_helmert_execution_query_v1(self, handle, complete, _error):
        self.calls.append(("query", handle.value))
        complete._obj.value = 1
        return 0

    def cugeo_proj_helmert_execution_wait_v1(self, handle, _error):
        self.calls.append(("wait", handle.value))
        return 0

    def cugeo_proj_helmert_execution_release_v1(self, handle, _error):
        self.calls.append(("execution_release", handle.value))
        return 7 if self.fail_release else 0

    def cugeo_proj_helmert_workspace_release_v1(self, handle, _error):
        self.calls.append(("workspace_release", handle.value))
        return 0

    def cugeo_proj_helmert_prepared_release_v1(self, handle):
        self.calls.append(("prepared_release", handle.value))


def test_helmert_execution_retains_owners_and_releases_native_lifecycle():
    library = _HelmertLibrary()
    owner = _Owner()
    retained = weakref.ref(owner)
    with mock.patch.object(execution, "_lib", return_value=library):
        value = execution.HelmertCudaExecution(
            ct.c_void_p(3),
            [owner],
            ("result",),
            ct.c_void_p(1),
            ct.c_void_p(2),
        )
        del owner
        gc.collect()
        assert retained() is not None
        for operation in (copy.copy, copy.deepcopy, pickle.dumps):
            with pytest.raises(TypeError):
                operation(value)
        assert value.query()
        assert value.wait() == ("result",)
        assert retained() is not None
        value.close()
        gc.collect()
        assert retained() is None

    assert library.calls == [
        ("query", 3),
        ("wait", 3),
        ("execution_release", 3),
        ("workspace_release", 2),
        ("prepared_release", 1),
    ]


def test_failed_native_release_retains_owners_for_retry():
    library = _HelmertLibrary()
    library.fail_release = True
    owner = _Owner()
    retained = weakref.ref(owner)
    with mock.patch.object(execution, "_lib", return_value=library):
        value = execution.HelmertCudaExecution(
            ct.c_void_p(3),
            [owner],
            ("result",),
            ct.c_void_p(1),
            ct.c_void_p(2),
        )
        del owner
        with pytest.raises(Exception):
            value.close()
        gc.collect()
        assert retained() is not None
        assert value._handle.value == 3

        library.fail_release = False
        value.close()
        gc.collect()
        assert retained() is None

    assert library.calls == [
        ("execution_release", 3),
        ("execution_release", 3),
        ("workspace_release", 2),
        ("prepared_release", 1),
    ]


def test_failed_finalizer_retains_owners_when_completion_is_unknown():
    library = _HelmertLibrary()
    library.fail_release = True
    owner = _Owner()
    retained = weakref.ref(owner)
    baseline = len(execution._ABANDONED_EXECUTIONS)
    with mock.patch.object(execution, "_lib", return_value=library):
        value = execution.HelmertCudaExecution(
            ct.c_void_p(3),
            [owner],
            ("result",),
            ct.c_void_p(1),
            ct.c_void_p(2),
        )
        del owner
        del value
        gc.collect()
        assert retained() is not None
        assert len(execution._ABANDONED_EXECUTIONS) == baseline + 1

    execution._ABANDONED_EXECUTIONS.pop()


def test_release_callback_failure_retains_owner_and_transformer_accounting():
    transformer = _Transformer()
    owner = _Owner()
    retained = weakref.ref(owner)
    should_fail = True

    def release(_handle):
        if should_fail:
            raise RuntimeError("completion unknown")

    value = execution._ExecutionLifecycle(
        object(),
        [owner],
        (),
        query=lambda _handle: False,
        wait=lambda _handle: None,
        release=release,
        transformer=transformer,
    )
    del owner
    with pytest.raises(RuntimeError, match="completion unknown"):
        value.close()
    gc.collect()
    assert retained() is not None
    assert transformer._native_handles.executions == 1

    should_fail = False
    value.close()
    gc.collect()
    assert retained() is None
    assert transformer._native_handles.executions == 0


@pytest.mark.parametrize("operation", ["query", "wait", "close"])
def test_execution_close_cannot_release_a_handle_in_use(operation):
    """Execution lifetime: query, wait and release cannot use a freed handle."""
    import threading

    entered, resume, released = (threading.Event() for _ in range(3))
    owner = _Owner()
    retained = weakref.ref(owner)

    def block():
        entered.set()
        if not resume.wait(10):
            raise TimeoutError("host probe did not resume execution call")

    def query(_handle):
        if operation == "query":
            block()
        return True

    def wait(_handle):
        if operation == "wait":
            block()

    def release(_handle):
        if operation == "close":
            block()
        released.set()

    value = execution._ExecutionLifecycle(
        object(), [owner], (), query=query, wait=wait, release=release
    )
    del owner
    errors = []

    def run():
        try:
            getattr(value, operation)()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(10)
        with pytest.raises(RuntimeError):
            value.close()
        gc.collect()
        assert retained() is not None
        assert not released.is_set()
    finally:
        resume.set()
        thread.join(10)
        assert not thread.is_alive()
        value.close()
    assert not errors
    gc.collect()
    assert retained() is None


def test_query_is_accepted_while_wait_borrows_execution():
    """Execution lifetime: query may observe an execution while another thread waits."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    entered, resume, released = (threading.Event() for _ in range(3))

    def wait(_handle):
        entered.set()
        if not resume.wait(10):
            raise TimeoutError("execution wait probe did not resume")

    value = execution._ExecutionLifecycle(
        object(), [object()], ("result",), query=lambda _handle: False,
        wait=wait, release=lambda _handle: released.set(),
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(value.wait)
            try:
                assert entered.wait(10)
                assert value.query() is False
                with pytest.raises(RuntimeError):
                    value.close()
                assert not released.is_set()
            finally:
                resume.set()
            assert future.result(timeout=10) == ("result",)
    finally:
        value.close()


def test_concurrent_completions_preserve_remaining_execution_owners():
    """Execution lifetime: completing leases cannot erase another execution's ownership."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from cugeo import proj

    transformer = proj.Transformer.from_crs(4326, 32631)
    owner = transformer._backend
    entered = threading.Barrier(3, timeout=10)
    resume = threading.Event()

    def release(_handle):
        entered.wait()
        if not resume.wait(10):
            raise TimeoutError("completion probe did not resume")

    def lease(callback):
        return execution._ExecutionLifecycle(
            object(), [object()], (), query=lambda _handle: True,
            wait=lambda _handle: None, release=callback, transformer=owner,
        )

    values = [lease(release), lease(release), lease(lambda _handle: None)]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(value.close) for value in values[:2]]
            try:
                entered.wait()
                values.append(lease(lambda _handle: None))
                with pytest.raises(RuntimeError):
                    transformer.close()
            finally:
                resume.set()
            for future in futures:
                future.result(timeout=10)
        with pytest.raises(RuntimeError):
            transformer.close()
        values[2].close()
        with pytest.raises(RuntimeError):
            transformer.close()
        values[3].close()
        transformer.close()
    finally:
        resume.set()
        for value in values:
            value.close()
        transformer.close()
