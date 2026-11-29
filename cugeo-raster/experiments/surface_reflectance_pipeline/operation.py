# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private supplied-stream ownership for blocking pipeline operations."""

import cupy as cp
from cugeo.raster import _core
from cugeo.raster._ffi.lifecycle import _close_resources, finalize_or_abort


class _Operation:
    """Retain submission dependencies before use; release only after completion.

    Call completed() only at an existing blocking boundary. Failed close keeps
    arrays and contexts for retry. A processing error carries cleanup_error and
    cleanup_owner when cleanup fails; close that owner before abandoning it.
    Omitted cleanup follows raster's fail-stop finalization policy.
    """

    def __init__(self, stream):
        self.stream = stream
        self._retained = []
        self._contexts = []
        self._pending = False
        self._active = True

    def keep(self, value):
        if not self._active:
            raise RuntimeError("Operation is closed")
        self._retained.append(value)
        self._pending = True
        return value

    def empty(self, shape, dtype):
        return self.keep(cp.empty(shape, dtype))

    def enter_context(self, context):
        self._contexts.append(context)
        return context.__enter__()

    def release(self, context):
        """Release a context whose last use has completed on the supplied stream."""
        context.__exit__(None, None, None)
        self._contexts.remove(context)

    def completed(self):
        self._pending = False

    def close(self):
        if not self._active:
            return
        if self._pending:
            self.stream.synchronize()
            self._pending = False
        while self._contexts:
            self._contexts[-1].__exit__(None, None, None)
            self._contexts.pop()
        self._retained.clear()
        self._active = False

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if not _close_resources((self,), error) and error is not None:
            error.cleanup_owner = self

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_active", _abort)
