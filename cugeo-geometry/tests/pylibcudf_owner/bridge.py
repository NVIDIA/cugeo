# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as c
from pathlib import Path

_lib = c.CDLL(str(Path(__file__).with_name('libownerbridge.so')))
_lib.owner_bridge_move.argtypes = [c.c_void_p]
_lib.owner_bridge_move.restype = c.c_void_p
_lib.owner_bridge_observe.argtypes = [c.c_void_p]
_lib.owner_bridge_observe.restype = c.c_int
_lib.owner_bridge_release.argtypes = [c.c_void_p, c.c_int]
_lib.owner_bridge_release.restype = None
_lib.owner_bridge_stats.argtypes = [c.POINTER(c.c_uint64)]
_lib.owner_bridge_stats.restype = None
_pointer = c.pythonapi.PyCapsule_GetPointer
_pointer.argtypes = [c.py_object, c.c_char_p]
_pointer.restype = c.c_void_p

class Owner:
    def __init__(self, capsule):
        self.pointer = _lib.owner_bridge_move(_pointer(capsule, b'arrow_device_array'))
        if not self.pointer:
            raise ValueError('expected an unconsumed Arrow device capsule')
    def release(self, thread=False):
        if self.pointer:
            pointer, self.pointer = self.pointer, None
            _lib.owner_bridge_release(pointer, int(thread))
    def __del__(self):
        self.release()

class Bridge:
    def observe_unconsumed(self, capsule):
        if not _lib.owner_bridge_observe(_pointer(capsule, b'arrow_device_array')):
            raise ValueError('expected an unconsumed Arrow device capsule')
    def wrap_device(self, capsule):
        return Owner(capsule)
    def stats(self):
        values = (c.c_uint64 * 7)()
        _lib.owner_bridge_stats(values)
        return tuple(values)
    def counters(self):
        s = self.stats()
        return s[:4] + (s[5],)
bridge = Bridge()
