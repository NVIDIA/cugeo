# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fail-stop finalization for native and asynchronous handle owners."""

from __future__ import annotations

import ctypes as ct
import os
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, NoReturn

from .errors import CugeoRasterError, close_preserving_primary


def require_creator_process(creator_pid: int | None, owner: str) -> None:
    if creator_pid != os.getpid():
        failure = CugeoRasterError(f"{owner} belongs to another process")
        failure.code = 1
        raise failure


def _close_resources(resources: Any, primary: BaseException | None = None) -> bool:
    """Close independent owners, retaining the primary error and cleanup facts.

    Without a primary error, raise the first cleanup failure after attempting
    the remaining owners. Return false when cleanup annotated a primary error.
    """
    failure: BaseException | None = None
    closed = True
    for resource in resources:
        try:
            if not close_preserving_primary(resource.close, primary):
                closed = False
        except BaseException as error:
            if failure is None:
                failure = error
            else:
                failure.add_note(f"cleanup also failed: {error}")
    if failure is not None and primary is None:
        raise failure
    return closed and failure is None


class HandleLifecycle:
    """Operate one pointer-to-pointer native owner without erasing semantics.

    Domain wrappers retain their public methods and result shaping. This
    component owns only the identical handle, retained-owner, lock-order,
    query/wait, retryable-close, and fail-stop-finalizer mechanics.
    """

    def __init__(
        self,
        handle_name: str,
        *,
        retained: tuple[tuple[str, Any], ...] = (),
        locks: tuple[str, ...] = (),
    ) -> None:
        if len(set(locks)) != len(locks):
            raise ValueError("lifecycle lock order contains a duplicate")
        self.handle_name = handle_name
        self.retained = retained
        self.locks = locks

    def _handle(self, owner: Any) -> Any:
        return getattr(owner, self.handle_name)

    def query(
        self,
        owner: Any,
        function: Any,
        error_factory: Callable[[], Any],
        check: Callable[[int, Any], None],
    ) -> bool:
        complete = ct.c_int()
        error = error_factory()
        check(function(self._handle(owner), ct.byref(complete), ct.byref(error)), error)
        return bool(complete.value)

    def wait(
        self,
        owner: Any,
        function: Any,
        error_factory: Callable[[], Any],
        check: Callable[[int, Any], None],
    ) -> None:
        error = error_factory()
        check(function(self._handle(owner), ct.byref(error)), error)

    def close(
        self,
        owner: Any,
        function: Any,
        error_factory: Callable[[], Any],
        check: Callable[[int, Any], None],
    ) -> None:
        with ExitStack() as stack:
            for lock_name in self.locks:
                stack.enter_context(getattr(owner, lock_name))
            handle = self._handle(owner)
            if not handle:
                self._clear_retained(owner)
                return
            error = error_factory()
            check(function(ct.byref(handle), ct.byref(error)), error)
            self._clear_retained(owner)

    def _clear_retained(self, owner: Any) -> None:
        for name, released_value in self.retained:
            setattr(owner, name, released_value)

    def finalize(self, owner: Any, abort: Callable[[], NoReturn]) -> None:
        finalize_or_abort(owner, self.handle_name, abort)


def finalize_or_abort(
    owner: Any,
    handle_name: str,
    abort: Callable[[], NoReturn],
) -> None:
    """Close an omitted native owner or fail-stop before owners are reclaimed."""
    if not getattr(owner, handle_name, None):
        return
    try:
        owner.close()
    except BaseException:
        abort()
