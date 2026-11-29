# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier managed admission progress, independent of CUDA execution."""

import contextlib
import threading
import unittest
from unittest import mock

from cugeo.raster._ffi import retirement as retirement
from cugeo.raster._ffi.errors import CugeoRasterError


class RetirementProgress(unittest.TestCase):
    def pending(self, context=17001, scope="tiff"):
        value = retirement._Pending(context, scope)
        self.addCleanup(value.complete)
        return value

    def assert_idle(self, probe):
        result = []
        thread = threading.Thread(target=lambda: result.append(probe.wait_progress(probe.observe())))
        thread.start()
        thread.join(5)
        try:
            self.assertFalse(thread.is_alive(), "failed admission still promises progress")
            self.assertEqual(result, [False])
        finally:
            for pending in tuple(probe.group.pending):
                pending.complete()
            thread.join(5)

    def test_completion_before_wait_is_not_lost(self):
        first, second = self.pending(), self.pending()
        observed = second.observe()
        first.complete()
        self.assertTrue(second.wait_progress(observed))
        self.assertFalse(second.wait_progress(second.observe()))

    def test_context_scope_and_process_are_isolated(self):
        current = self.pending()
        self.pending(17002)
        self.pending(scope="jpeg2000")
        self.assertFalse(current.wait_progress(current.observe()))
        with mock.patch.object(retirement.os, "getpid", return_value=current.pid + 1):
            with self.assertRaises(CugeoRasterError):
                current.observe()

    def test_registration_and_any_completion_wake_waiter(self):
        first, unrelated, waiter = self.pending(), self.pending(), self.pending()
        entered = threading.Event()
        result = []
        observed = waiter.observe()
        condition_wait = waiter.group.condition.wait

        def wait():
            result.append(waiter.wait_progress(observed))

        def observe_wait(*args, **kwargs):
            entered.set()
            return condition_wait(*args, **kwargs)

        thread = threading.Thread(target=wait)
        with mock.patch.object(waiter.group.condition, "wait", observe_wait):
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                first.complete()
                thread.join(5)
                self.assertFalse(thread.is_alive())
                self.assertEqual(result, [True])
            finally:
                unrelated.complete()
                thread.join(5)

    def test_mutually_busy_submissions_do_not_wait_for_each_other(self):
        first, second = self.pending(), self.pending()
        barrier = threading.Barrier(2)
        results = []

        def busy(pending):
            observed = pending.observe()
            barrier.wait()
            result = pending.wait_progress(observed)
            pending.complete(False)
            results.append(result)

        threads = [threading.Thread(target=busy, args=(value,)) for value in (first, second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(results, [False, False])

    def test_start_failure_drains_and_allocation_error_is_not_retried(self):
        with mock.patch.object(retirement.cuda_driver, "current_context", return_value=17003), \
                mock.patch.object(retirement.cuda_driver, "CudaContext", return_value=contextlib.nullcontext()):
            finish = mock.Mock()
            with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("start failed")):
                with self.assertRaises(RuntimeError):
                    retirement.submit_managed(lambda: None, finish, [], scope="tiff")
            finish.assert_called_once()
            probe = self.pending(17003)
            self.assert_idle(probe)
            probe.complete()
            failure = CugeoRasterError("allocation", code=8)
            submit = mock.Mock(side_effect=failure)
            with self.assertRaises(CugeoRasterError) as caught:
                retirement.submit_managed(submit, finish, scope="tiff")
            self.assertIs(caught.exception, failure)
            submit.assert_called_once()

    def test_constructor_and_publication_failures_remove_admission(self):
        class RejectJobs(list):
            def __setitem__(self, key, value):
                if failure == "prune":
                    raise MemoryError("publication pruning failed")
                return super().__setitem__(key, value)

            def append(self, value):
                raise MemoryError("publication failed")

        with mock.patch.object(retirement.cuda_driver, "current_context", return_value=17004):
            for failure in ("constructor", "prune", "publication"):
                with self.subTest(failure=failure):
                    finish = mock.Mock()
                    if failure == "constructor":
                        patch = mock.patch.object(threading, "Thread", side_effect=MemoryError("constructor"))
                    else:
                        patch = contextlib.nullcontext()
                    with patch, self.assertRaises(MemoryError):
                        retirement.submit_managed(lambda: None, finish, RejectJobs(), scope="tiff")
                    finish.assert_called_once()
                    probe = self.pending(17004)
                    self.assert_idle(probe)
                    probe.complete()
