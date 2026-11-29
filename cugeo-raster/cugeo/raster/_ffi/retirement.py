# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain an ordinary operation until its context-bound completion and cleanup."""

from __future__ import annotations

import threading
import os
from collections.abc import Callable
from typing import Any
from . import cuda_driver
from .library import _abort_process
from .errors import CugeoRasterError, ErrorCode
from .lifecycle import require_creator_process


class _Progress:
    def __init__(self):
        self.condition = threading.Condition()
        self.pending = set()
        self.completed = 0


_progress = {}


class _Pending:
    def __init__(self, context, scope):
        self.pid = os.getpid()
        self.context = context
        self.group = _progress.setdefault((self.pid, context, scope), _Progress())
        self.waiting = False
        with self.group.condition:
            self.group.pending.add(self)

    def observe(self):
        require_creator_process(self.pid, "managed retirement")
        with self.group.condition:
            return self.group.completed

    def wait_progress(self, observed):
        require_creator_process(self.pid, "managed retirement")
        with self.group.condition:
            self.waiting = True
            self.group.condition.notify_all()
            try:
                while self.group.completed == observed:
                    if not any(other is not self and not other.waiting
                               for other in self.group.pending):
                        return False
                    self.group.condition.wait()
                return True
            finally:
                self.waiting = False

    def complete(self, progress=True):
        require_creator_process(self.pid, "managed retirement")
        with self.group.condition:
            if self not in self.group.pending:
                return
            self.group.pending.remove(self)
            self.group.completed += bool(progress)
            self.group.condition.notify_all()


def submit_managed(submit, finish, jobs=None, *, scope=None):
    """Retry busy submission only after matching managed completion advances.

    Register before native submission so other threads can observe admission
    before retirement publication. Waiting submissions cannot promise progress
    to each other. Context and coarse decoder scope exclude unrelated work.
    """
    context = cuda_driver.current_context(cuda_driver.driver)
    pending = _Pending(context, scope)
    try:
        while True:
            observed = pending.observe()
            try:
                result = submit()
                break
            except CugeoRasterError as error:
                if error.code != ErrorCode.WOULD_BLOCK:
                    raise
                if not pending.wait_progress(observed):
                    pending.complete(False)
                    raise
    except BaseException:
        pending.complete()
        raise
    retire_operation(finish, jobs, scope=scope, _pending=pending)
    return result


def retire_operation(finish: Callable[[], Any], jobs: list[Any] | None = None,
                     *, scope=None, _pending=None) -> None:
    pending = _pending or _Pending(cuda_driver.current_context(cuda_driver.driver), scope)
    require_creator_process(pending.pid, "managed retirement")
    context = pending.context

    def retire() -> None:
        try:
            with cuda_driver.CudaContext(context, cuda_driver.driver):
                finish()
        except BaseException:
            _abort_process()
        finally:
            pending.complete()

    job = None
    try:
        job = threading.Thread(target=retire, name="cugeo-raster-retirement", daemon=False)
        if jobs is not None:
            jobs[:] = [other for other in jobs if other.is_alive()]
            jobs.append(job)
        job.start()
    except BaseException:
        if jobs is not None and job in jobs:
            jobs.remove(job)
        try:
            finish()
        finally:
            pending.complete()
        raise
