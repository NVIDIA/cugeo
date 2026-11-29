# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import unittest
from unittest import mock

import cugeo.proj
from cugeo.proj._ffi.library import _check
from cugeo.proj._ffi.structures import _Error, UnsupportedError as LegacyUnsupportedError
from cugeo.proj.execution import _ExecutionLifecycle, _NativeHandles


class TestExecutionLifecycle(unittest.TestCase):
    def test_close_releases_owners_and_accounting_when_wait_fails(self):
        transformer = type("Transformer", (), {"_native_handles": _NativeHandles()})()
        released = []

        def fail_wait(_handle):
            raise cugeo.proj.CudaError("asynchronous failure")

        execution = _ExecutionLifecycle(
            object(),
            [object()],
            (),
            query=lambda _handle: False,
            wait=fail_wait,
            release=released.append,
            transformer=transformer,
            wait_before_release=True,
        )

        with self.assertRaisesRegex(cugeo.proj.CudaError, "asynchronous failure"):
            execution.close()

        self.assertEqual(len(released), 1)
        self.assertIsNone(execution._handle)
        self.assertEqual(execution._owners, ())
        self.assertEqual(transformer._native_handles.executions, 0)
        execution.close()
        self.assertEqual(len(released), 1)

    def test_close_retains_leases_and_accounting_when_release_fails(self):
        transformer = type("Transformer", (), {"_native_handles": _NativeHandles()})()
        handle = object()
        owner = object()
        attempts = 0

        def fail_release(_handle):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("release failure")

        execution = _ExecutionLifecycle(
            handle,
            [owner],
            (),
            query=lambda _handle: False,
            wait=lambda _handle: None,
            release=fail_release,
            transformer=transformer,
        )

        with self.assertRaisesRegex(RuntimeError, "release failure"):
            execution.close()

        self.assertIs(execution._handle, handle)
        self.assertEqual(execution._owners, (owner,))
        self.assertEqual(transformer._native_handles.executions, 1)

        execution.close()
        self.assertIsNone(execution._handle)
        self.assertEqual(execution._owners, ())
        self.assertEqual(transformer._native_handles.executions, 0)

    def test_failed_wait_and_release_retain_leases_for_retry(self):
        transformer = type("Transformer", (), {"_native_handles": _NativeHandles()})()
        handle = object()
        owner = object()
        wait = mock.Mock(side_effect=cugeo.proj.CudaError("wait failure"))
        release = mock.Mock(side_effect=RuntimeError("release failure"))
        execution = _ExecutionLifecycle(
            handle,
            [owner],
            (),
            query=lambda _handle: False,
            wait=wait,
            release=release,
            transformer=transformer,
            wait_before_release=True,
        )

        with self.assertRaisesRegex(RuntimeError, "release failure"):
            execution.close()

        wait.assert_called_once_with(handle)
        release.assert_called_once_with(handle)
        self.assertIs(execution._handle, handle)
        self.assertEqual(execution._owners, (owner,))
        self.assertEqual(transformer._native_handles.executions, 1)

        wait.side_effect = None
        release.side_effect = None
        execution.close()
        self.assertIsNone(execution._handle)
        self.assertEqual(transformer._native_handles.executions, 0)


class TestPublicErrors(unittest.TestCase):
    def test_every_native_error_code_has_a_distinct_public_type(self):
        expected = {
            1: cugeo.proj.InvalidArgumentError,
            2: cugeo.proj.UnsupportedError,
            3: cugeo.proj.ProjError,
            4: cugeo.proj.BufferError,
            5: cugeo.proj.WorkspaceBusyError,
            6: cugeo.proj.CudaUnavailableError,
            7: cugeo.proj.CudaError,
            8: cugeo.proj.CaptureError,
            9: cugeo.proj.InvalidCrsError,
            10: cugeo.proj.MissingResourceError,
            11: cugeo.proj.ProjVersionRequiredError,
            12: cugeo.proj.OutOfMemoryError,
            255: cugeo.proj.InternalError,
        }
        self.assertEqual(len(set(expected.values())), len(expected))
        for code, exception_type in expected.items():
            with self.subTest(code=code):
                error = _Error()
                error.abi_size = ct.sizeof(_Error)
                error.code = code
                error.message = f"error {code}".encode()
                with self.assertRaises(exception_type):
                    _check(code, error)

    def test_existing_exception_compatibility_is_preserved(self):
        self.assertIs(cugeo.proj.UnsupportedError, LegacyUnsupportedError)
        self.assertTrue(issubclass(cugeo.proj.UnsupportedError, ValueError))
        self.assertTrue(issubclass(cugeo.proj.CudaUnavailableError, RuntimeError))
        value_error_types = (
            cugeo.proj.InvalidArgumentError,
            cugeo.proj.ProjError,
            cugeo.proj.BufferError,
            cugeo.proj.WorkspaceBusyError,
            cugeo.proj.CudaError,
            cugeo.proj.CaptureError,
            cugeo.proj.InvalidCrsError,
            cugeo.proj.MissingResourceError,
            cugeo.proj.ProjVersionRequiredError,
            cugeo.proj.InternalError,
        )
        self.assertTrue(all(issubclass(value, ValueError) for value in value_error_types))
        self.assertTrue(issubclass(cugeo.proj.OutOfMemoryError, MemoryError))
        self.assertFalse(issubclass(cugeo.proj.OutOfMemoryError, ValueError))
        self.assertFalse(issubclass(cugeo.proj.CudaError, MemoryError))
        self.assertTrue(
            all(
                issubclass(value, cugeo.proj.CugeoProjError)
                for value in (
                    *value_error_types,
                    cugeo.proj.UnsupportedError,
                    cugeo.proj.CudaUnavailableError,
                    cugeo.proj.OutOfMemoryError,
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
