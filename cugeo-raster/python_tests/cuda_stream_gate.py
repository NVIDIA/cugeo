# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-side stream gate for live-GPU tests."""

from __future__ import annotations

import ctypes as ct
import threading
import time
from collections.abc import Callable
from typing import Any


_CU_MEMHOSTALLOC_DEVICEMAP = 2
_CU_STREAM_WAIT_VALUE_GEQ = 0


class MappedWords:
    """Preallocated mapped words; close opens and drains every borrowing gate first."""

    def __init__(self, driver: ct.CDLL, count: int) -> None:
        if count <= 0:
            raise ValueError("gate word count must be positive")
        self._driver = driver
        self._gates: dict[int, StreamGate] = {}
        self._used: set[int] = set()
        self._host = 0
        self._count = count
        for name, argtypes in {
            "cuMemHostAlloc": [ct.POINTER(ct.c_void_p), ct.c_size_t, ct.c_uint],
            "cuMemHostGetDevicePointer_v2": [ct.POINTER(ct.c_uint64), ct.c_void_p, ct.c_uint],
            "cuMemFreeHost": [ct.c_void_p],
        }.items():
            getattr(driver, name).argtypes = argtypes
            getattr(driver, name).restype = ct.c_int
        host = ct.c_void_p()
        _check(driver.cuMemHostAlloc(ct.byref(host), count * 4, _CU_MEMHOSTALLOC_DEVICEMAP), "cuMemHostAlloc")
        self._host = int(host.value)
        try:
            self._words = (ct.c_uint32 * count).from_address(self._host)
            self._words[:] = [0] * count
            device = ct.c_uint64()
            _check(driver.cuMemHostGetDevicePointer_v2(ct.byref(device), host, 0), "cuMemHostGetDevicePointer")
            self._device = device.value
        except BaseException:
            self.close()
            raise

    def borrow(self, index: int, gate: StreamGate) -> tuple[int, int]:
        if not self._host or not 0 <= index < self._count or index in self._used:
            raise ValueError("gate word is unavailable")
        self._used.add(index)
        self._gates[index] = gate
        return self._host + 4 * index, self._device + 4 * index

    def release(self, index: int) -> None:
        del self._gates[index]

    def __enter__(self) -> MappedWords:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        gates = list(self._gates.values())
        for gate in gates:
            gate.claim()
            gate.open()
        failures = []
        for gate in gates:
            try:
                gate.close()
            except BaseException as error:
                failures.append(error)
        if not self._gates and self._host:
            _check(self._driver.cuMemFreeHost(ct.c_void_p(self._host)), "cuMemFreeHost")
            self._host = 0
        if failures:
            raise RuntimeError("; ".join(map(str, failures)))


class StreamGate:
    """Hold all work queued on `stream` after construction until the gate opens.

    `stream` is a CUDA stream handle or an object whose `ptr` is one; `cuda` and `driver`
    are the loaded CUDA Runtime and Driver libraries, and the constructing thread has the
    stream's context current. The stream waits, with cuStreamWaitValue32, on a
    device-mapped pinned host word that `open` sets.

    With `timeout` or `open_when`, a watchdog thread, with `context` current when given,
    polls `open_when` every 50 ms and opens the gate once it returns True, or after
    `timeout` seconds (default 30); it records the reason in `opened_by` ("condition",
    "timeout" or the error it raised). `claim` races the watchdog: a claim that succeeds
    proves the gate was still closed, and stops the watchdog from opening it.

    Borrowing `words[index]` arms without allocating. The watchdog starts before the
    arming call. `before_open` runs after a watchdog claim and before the host write;
    it must not block or call CUDA. Its failure is raised by `close` after opening
    and draining. `close` opens and synchronizes the stream before releasing its
    word; a failed drain retains the word.
    """

    def __init__(
        self,
        cuda: ct.CDLL,
        driver: ct.CDLL,
        stream: Any,
        *,
        context: int | None = None,
        timeout: float | None = None,
        open_when: Callable[[], bool] | None = None,
        words: MappedWords | None = None,
        index: int = 0,
        before_open: Callable[[str], None] | None = None,
    ) -> None:
        for name, argtypes in {
            "cuStreamWaitValue32_v2": [ct.c_void_p, ct.c_uint64, ct.c_uint32, ct.c_uint],
            "cuCtxSetCurrent": [ct.c_void_p],
        }.items():
            getattr(driver, name).argtypes = argtypes
            getattr(driver, name).restype = ct.c_int
        cuda.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        cuda.cudaStreamSynchronize.restype = ct.c_int
        self._cuda = cuda
        self._driver = driver
        self._stream = int(getattr(stream, "ptr", stream))
        self._lock = threading.Lock()
        self._claimed = False
        self._stop = threading.Event()
        self._watchdog: threading.Thread | None = None
        self._host = 0
        self._error: BaseException | None = None
        self._before_open = before_open
        self._index = index
        self._owned_words = words is None
        self._words = MappedWords(driver, 1) if words is None else words
        self.opened_by: str | None = None
        try:
            self._host, device = self._words.borrow(index, self)
            self._word = ct.c_uint32.from_address(self._host)
            if timeout is not None or open_when is not None:
                watchdog = threading.Thread(
                    target=self._watch,
                    args=(context, 30.0 if timeout is None else timeout, open_when),
                    daemon=True,
                )
                watchdog.start()
                self._watchdog = watchdog
            _check(
                driver.cuStreamWaitValue32_v2(
                    ct.c_void_p(self._stream), ct.c_uint64(device), 1, _CU_STREAM_WAIT_VALUE_GEQ
                ),
                "cuStreamWaitValue32",
            )
        except BaseException as error:
            try:
                self.close()
            except RuntimeError as cleanup:
                error.add_note(f"closing the gate after the failure also failed: {cleanup}")
            raise

    def _watch(
        self,
        context: int | None,
        timeout: float,
        open_when: Callable[[], bool] | None,
    ) -> None:
        deadline = time.monotonic() + timeout
        reason = "timeout"
        try:
            if context is not None:
                _check(self._driver.cuCtxSetCurrent(ct.c_void_p(context)), "cuCtxSetCurrent")
            while not self._stop.wait(0.05):
                if open_when is not None and open_when():
                    reason = "condition"
                    break
                if time.monotonic() >= deadline:
                    break
        except BaseException as error:
            reason = f"error: {error!r}"
        if not self._stop.is_set() and self.claim():
            self.opened_by = reason
            try:
                if self._before_open is not None:
                    self._before_open(reason)
            except BaseException as error:
                self._error = error
            finally:
                self.open()

    def claim(self) -> bool:
        """Return True if the gate was still closed and is now this caller's."""
        with self._lock:
            if self._claimed:
                return False
            self._claimed = True
            return True

    def open(self) -> None:
        if self._host:
            self._word.value = 1

    def __enter__(self) -> "StreamGate":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        self.claim()
        self.open()
        if self._watchdog is not None:
            self._watchdog.join()
            self._watchdog = None
        self._free()
        if self._owned_words:
            self._words.close()
        if self._error is not None:
            raise RuntimeError("gate before_open failed") from self._error

    def _free(self) -> None:
        if not self._host:
            return
        _check(self._cuda.cudaStreamSynchronize(ct.c_void_p(self._stream)), "cudaStreamSynchronize")
        self._host = 0
        self._words.release(self._index)


def _check(code: int, operation: str) -> None:
    if code != 0:
        raise RuntimeError(f"{operation} failed with CUDA status {code}")
