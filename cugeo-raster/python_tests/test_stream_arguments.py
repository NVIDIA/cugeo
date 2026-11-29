# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier execution argument admission; no CUDA runtime is invoked."""

import ctypes as ct
import sys
import unittest
from unittest import mock

import numpy as np

from cugeo.raster._ffi.arrays import _cuda_stream, _cuda_array_producer_stream


class Protocol:
    def __init__(self, result):
        self.result = result

    def __cuda_stream__(self):
        return self.result


class StreamArguments(unittest.TestCase):
    def test_explicit_representations_retain_owner_without_cupy(self):
        class Indexable:
            def __index__(self):
                return 19

        with mock.patch.dict(sys.modules, {"cupy": None}):
            indexed = Indexable()
            self.assertEqual(_cuda_stream(indexed), (19, indexed))
            for handle in (0, 1, 2, 19, np.int64(19), np.uintp(19), ct.c_size_t(-1).value):
                for owner in (handle, ct.c_void_p(int(handle)), Protocol((0, handle)),
                              mock.Mock(ptr=handle), mock.Mock(ptr=ct.c_void_p(int(handle)))):
                    if isinstance(owner, mock.Mock):
                        del owner.__cuda_stream__
                    with self.subTest(handle=handle, owner=type(owner)):
                        value, retained = _cuda_stream(owner)
                        self.assertEqual(value, handle)
                        self.assertIs(retained, owner)

    def test_protocol_takes_precedence_over_ptr(self):
        stream = Protocol((0, 23))
        stream.ptr = 37
        self.assertEqual(_cuda_stream(stream), (23, stream))

    def test_invalid_protocol_and_handles(self):
        for owner in (True, False, -1, 1.25, "19", ct.c_size_t(-1).value + 1,
                      Protocol((True, 19)), Protocol((1, 19)), Protocol((0, True)),
                      Protocol((0, -1)), Protocol((0, 1.25)), Protocol((0,)),
                      Protocol([0, 19]), Protocol(None), Protocol((0, ct.c_void_p(19))),
                      type("InvalidProtocol", (), {"__cuda_stream__": None, "ptr": 19})()):
            with self.subTest(owner=owner), self.assertRaises((TypeError, ValueError)):
                _cuda_stream(owner)
        for boolean in (np.bool_(False), np.bool_(True)):
            for owner in (boolean, Protocol((boolean, 19)), Protocol((0, boolean)),
                          type("Pointer", (), {"ptr": boolean})()):
                with self.subTest(owner=owner), self.assertRaises((TypeError, ValueError)):
                    _cuda_stream(owner)

    def test_omission_selects_current_stream_and_retains_it(self):
        current = Protocol((0, 29))
        provider = mock.Mock()
        provider.cuda.get_current_stream.return_value = current
        with mock.patch.dict(sys.modules, {"cupy": provider}):
            self.assertEqual(_cuda_stream(None), (29, current))
            self.assertEqual(_cuda_stream(0), (0, 0))
            provider.cuda.get_current_stream.assert_called_once_with()

    def test_omission_without_cupy_is_missing_capability(self):
        from cugeo.raster.errors import UnsupportedError
        with mock.patch.dict(sys.modules, {"cupy": None}), self.assertRaises(UnsupportedError) as failure:
            _cuda_stream(None)
        self.assertEqual(failure.exception.code, 2)

    def test_execution_zero_does_not_admit_producer_zero(self):
        self.assertEqual(_cuda_stream(0), (0, 0))
        with self.assertRaises(ValueError):
            _cuda_array_producer_stream({"stream": 0}, "source")
