# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Requested host storage for the CRS constructor's JSON and metadata schema."""

import ctypes as ct
import json
import math
import sys
import weakref
from types import MappingProxyType
from types import CodeType

from .errors import InvalidArgumentError, ResourceLimitError
from ._ffi.structures import _PreparationInfo
from ._ffi.library import _error


_PTR = ct.sizeof(ct.c_void_p)
_SIZE_MAX = ct.c_size_t(-1).value
_STR = sys.getsizeof("")
_BYTES = sys.getsizeof(b"")
_EMPTY_DICT = sys.getsizeof({})
_DICT = sys.getsizeof({0: None})
_LIST = sys.getsizeof([])
_TUPLE = sys.getsizeof(())
_EMPTY_SET = sys.getsizeof(set())
_SET_ENTRY = sys.getsizeof({0})
_VIEW = sys.getsizeof(memoryview(b''))
_PROXY = sys.getsizeof(MappingProxyType({}))
_ENCODER = json.JSONEncoder(allow_nan=False)
_ENCODER_GENERATOR_BYTES = sys.getsizeof(_ENCODER.iterencode({}))
_FUNCTION = sys.getsizeof(lambda: None)
_CELL = sys.getsizeof((lambda value: lambda: value)(None).__closure__[0])
_ENCODER_CODES = tuple(code for owner in (json.encoder._make_iterencode, json.JSONEncoder.iterencode)
    for code in owner.__code__.co_consts if isinstance(code, CodeType))
_ENCODER_GENERATOR_BOUND = _ENCODER_GENERATOR_BYTES+_PTR*max(
    code.co_nlocals+len(code.co_freevars)+len(code.co_cellvars)+code.co_stacksize
    for code in _ENCODER_CODES)
_ENCODER_FACTORY = sys.getsizeof(_ENCODER.default)+_EMPTY_DICT+sum(
    _FUNCTION+2*_TUPLE+len(code.co_freevars)*(_PTR+_CELL)+code.co_argcount*_PTR
    for code in _ENCODER_CODES)
_WALK_CONTROLS = (sys.getsizeof(enumerate(()))+sys.getsizeof({}.items())
    +sys.getsizeof(iter({}.items()))+sys.getsizeof((0, 0, 0))
    +3*sys.getsizeof(ct.c_size_t(-1).value))
_GC = sys.getsizeof(())-().__sizeof__()
_OWNER_CONTROLS = (sys.getsizeof(object.__new__(weakref.finalize._Info))
    +sys.getsizeof(object.__new__(weakref.finalize))
    +sys.getsizeof(weakref.ref(_ENCODER))+sys.getsizeof((None,))
    +sys.getsizeof(ct.c_void_p())+2*_DICT)
_FACT_CONTROLS = 2*_DICT*8+8*sys.getsizeof(ct.c_size_t(-1).value)+sys.getsizeof(MappingProxyType({}))
_CONTROLS = (ct.sizeof(_PreparationInfo)+sys.getsizeof(_PreparationInfo())
    +ct.sizeof(_error())+sys.getsizeof(_error())+sys.getsizeof(ct.c_void_p())
    +sys.getsizeof(ct.c_size_t())+sys.getsizeof(ct.c_char())
    +sys.getsizeof(_ENCODER)+sys.getsizeof({})+sys.getsizeof(MappingProxyType({})))


def _count(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < int(positive) or value > ct.c_size_t(-1).value:
        raise InvalidArgumentError(f"{name} is outside size_t range")
    return value


def _quoted_size(text):
    result = 2
    for char in str.__iter__(text):
        code = ord(char)
        result += (2 if char in '\\"\b\f\n\r\t' else
                   6 if code < 32 or 126 < code <= 65535 else
                   12 if code > 65535 else 1)
    return result


class Preparation:
    __slots__ = ('limit', 'supplied', 'current', 'peak', 'external', 'native_retained', 'construction_retained')

    def __init__(self, limit, retained):
        self.limit = None if limit is None else _count(limit, 'memory_budget_bytes', positive=True)
        self.supplied = _count(retained, 'retained_input_bytes')
        self.current = self.peak = self.supplied
        self.external = 0
        self.native_retained = 0
        self.construction_retained = 0
        self.retain(_CONTROLS+sys.getsizeof(self))

    def check(self, transient):
        required = self.current+transient
        self.peak = max(self.peak, required)
        if required > _SIZE_MAX or (self.limit is not None and required > self.limit):
            error = ResourceLimitError('CRS preparation exceeds its capacity')
            error.memory_info = self.info(admitted=False)
            raise error

    def retain(self, size):
        self.check(size)
        self.current += size

    def release(self, size):
        self.current -= size

    def native_facts(self, facts):
        self.peak = max(self.peak, facts.peak_bytes)
        if facts.admitted:
            self.current = facts.retained_bytes

    def facts(self):
        value = _PreparationInfo()
        value.abi_size = ct.sizeof(value)
        return value

    def info(self, *, admitted=True, retained_result=None):
        if self.limit is None:
            return None
        return MappingProxyType(dict(memory_budget_bytes=self.limit,
            retained_input_bytes=self.supplied,
            retained_bytes=(self.current-self.supplied if retained_result is None
                            else retained_result) if admitted else None,
            known_peak_bytes=self.peak if admitted else None,
            required_bytes=None if admitted else self.peak,
            external_input_bytes=self.external,
            external_resources_bytes=None,
            opaque_resources_bytes=None))

    def owner_controls(self, cls):
        required = cls.__basicsize__+_GC+_OWNER_CONTROLS+_FACT_CONTROLS
        self.retain(required)
        return required

    def retained_metadata(self, metadata, axes):
        self.check(2*_SET_ENTRY*(20+10*axes))
        seen = set()

        def visit(value):
            if value is None or isinstance(value, bool) or id(value) in seen:
                return 0
            seen.add(id(value))
            result = sys.getsizeof(value)
            if isinstance(value, dict):
                for key, item in value.items():
                    result += visit(key)+visit(item)
            elif isinstance(value, tuple):
                for item in value:
                    result += visit(item)
            elif hasattr(value, '__dataclass_fields__'):
                for name in value.__dataclass_fields__:
                    result += visit(getattr(value, name))
            return result

        return visit(metadata)+_PROXY

    def integer(self, value, convert):
        # log10(2) < 30103/100000. This bounds the returned decimal text
        # without invoking the integer-string digit limit or changing it.
        size = (int.bit_length(value)*30103)//100000+2
        self.check(_STR+size)
        text = convert(value)
        self.retain(str.__sizeof__(text))
        return text

    def mapping(self, value):
        self.retain(_EMPTY_DICT)
        result = {}
        charged = _EMPTY_DICT
        for key in value:
            # One minimum hash table per pair bounds partially filled tables;
            # both old and replacement tables can overlap while growing.
            replacement = 2*_DICT*(len(result)+1)
            self.check(replacement)
            result[key] = value[key]
            self.release(charged)
            charged = replacement
            self.retain(charged)
        return result

    def json_snapshot(self, value, active=None):
        if not isinstance(value, (dict, list, tuple)):
            return value
        if active is None:
            self.check(_EMPTY_SET)
            active = set()
        if id(value) in active:
            raise ValueError('Circular reference detected')
        self.check((2*_SET_ENTRY+_WALK_CONTROLS)*(len(active)+1))
        active.add(id(value))
        if isinstance(value, dict):
            self.retain(_EMPTY_DICT)
            result = {}
            charged = _EMPTY_DICT
            for key, item in value.items():
                replacement = 2*_DICT*(len(result)+1)
                self.check(replacement)
                item = self.json_snapshot(item, active)
                result[key] = item
                self.release(charged)
                charged = replacement
                self.retain(charged)
        else:
            self.retain(_LIST)
            result = []
            charged = _LIST
            for item in value:
                replacement = _LIST+2*(len(result)+5)*_PTR
                self.check(replacement)
                item = self.json_snapshot(item, active)
                result.append(item)
                self.release(charged)
                charged = replacement
                self.retain(charged)
        active.remove(id(value))
        return result

    def json_shape(self, value, active=None):
        if isinstance(value, str):
            length = _quoted_size(value)
            return length, length, 0
        if value is None:
            return 4, 4, 0
        if isinstance(value, bool):
            return (4 if value else 5), 5, 0
        if isinstance(value, int):
            length = (int.bit_length(value)*30103)//100000+2
            return length, length, 0
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError('Out of range float values are not JSON compliant')
            return 24, 24, 0
        if not isinstance(value, (dict, list, tuple)):
            raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')
        if active is None:
            self.check(_EMPTY_SET)
            active = set()
        if id(value) in active:
            raise ValueError('Circular reference detected')
        self.check((2*_SET_ENTRY+_WALK_CONTROLS)*(len(active)+1))
        active.add(id(value))
        total, chunk, depth = 2, 2, 1
        entries = value.items() if isinstance(value, dict) else enumerate(value)
        for index, (key, child) in enumerate(entries):
            total += 2 if index else 0
            if isinstance(value, dict):
                if isinstance(key, str):
                    key_size = _quoted_size(key)
                elif key is None or isinstance(key, (int, float, bool)):
                    key_size = self.json_shape(key, active)[0]+2
                else:
                    raise TypeError('JSON keys must be str, int, float, bool or None')
                total += key_size+2
                chunk = max(chunk, key_size)
            length, child_chunk, child_depth = self.json_shape(child, active)
            total += length
            chunk, depth = max(chunk, child_chunk+2), max(depth, child_depth+1)
        active.remove(id(value))
        return total, chunk, depth

    def request(self, value):
        length, chunk, depth = self.json_shape(value)
        # Iterencode emits one escaped scalar at a time. Reserve its Unicode
        # and ASCII byte copy plus active generator/marker controls; the
        # final request has one caller-owned NUL-terminated backing.
        controls = (depth+1)*_ENCODER_GENERATOR_BOUND+depth*(2*_DICT+_TUPLE+_LIST)
        self.check(_ENCODER_FACTORY+controls+2*chunk+_STR+_BYTES+2*_VIEW
            +sys.getsizeof(bytearray())+length+2)
        # Recursive encoder closures can await cyclic collection after their
        # generator finishes; keep their requested control bound retained.
        self.retain(_ENCODER_FACTORY)
        self.construction_retained += _ENCODER_FACTORY
        output = bytearray(length+1)
        view = memoryview(output)
        cursor = 0
        for part in _ENCODER.iterencode(value):
            encoded = part.encode('ascii')
            end = cursor+len(encoded)
            if end > length:
                raise RuntimeError('CRS JSON extent changed during construction')
            view[cursor:end] = encoded
            cursor = end
        output[cursor] = 0
        del view
        retained = sys.getsizeof(output)
        self.retain(retained)
        return output, retained

    def metadata(self, length, axes):
        # The fixed info schema has nine outer fields and seven per axis.
        # Decode retains its input/Unicode text, key cache and string values;
        # replacing axis dictionaries overlaps the decoded list with slots
        # and the final tuple. One minimum table per member covers growth.
        strings = 20+13*axes
        objects = 2*_DICT*(9+7*axes)+(_LIST+2*(axes+4)*_PTR)
        objects += _TUPLE+axes*(_TUPLE+9*_PTR)
        objects += strings*_STR+4*length+axes*sys.getsizeof(0.0)
        transient = _BYTES+length+_STR+4*length
        self.check(objects+transient)
        return objects
