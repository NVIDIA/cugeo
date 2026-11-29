# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deferred Rust dataframe intent over file and registered table descriptions."""
import json

from . import _rust


class ColumnExpr:
    """An opaque scoped expression; labels and types resolve during collection."""

    __slots__ = ("_native",)

    def __init__(self, native):
        if not isinstance(native, _rust.ColumnExpr):
            raise TypeError("ColumnExpr values come from frame[label], frame.geometry or expression.area")
        self._native = native

    def __repr__(self):
        return repr(self._native)

    @property
    def area(self):
        """Planar area in squared coordinate units; NULL propagates, EMPTY is zero."""
        return ColumnExpr(self._native.area)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        raise TypeError("NumPy operands are unsupported")

    def __bool__(self):
        raise TypeError("ColumnExpr has no Python truth value; use &, | and ~")

    def _binary(self, operation, other, reflected=False):
        value = other._native if isinstance(other, ColumnExpr) else other
        return ColumnExpr(self._native.binary(operation, value, reflected))

    def __eq__(self, other): return self._binary("eq", other)
    def __ne__(self, other): return self._binary("ne", other)
    def __lt__(self, other): return self._binary("lt", other)
    def __le__(self, other): return self._binary("le", other)
    def __gt__(self, other): return self._binary("gt", other)
    def __ge__(self, other): return self._binary("ge", other)
    def __and__(self, other): return self._binary("and", other)
    def __or__(self, other): return self._binary("or", other)
    def __rand__(self, other): return self._binary("and", other, True)
    def __ror__(self, other): return self._binary("or", other, True)
    def __invert__(self): return ColumnExpr(self._native.unary("not"))

    def is_null(self):
        """Test NULL independently of nullable equality."""
        return ColumnExpr(self._native.unary("is_null"))

    def is_not_null(self):
        """Test whether this value is present."""
        return ColumnExpr(self._native.unary("is_not_null"))


class LazyFrame:
    """Deferred reads, logical geometry and ordered label or named expression projections.

    Construction performs no IO.
    """

    __slots__ = ("_native",)

    def __init__(self, source):
        from . import RegisteredTable, Table, _source_json

        if isinstance(source, Table):
            self._native = _rust.LazyFrame(json.dumps(_source_json(source)))
        elif isinstance(source, RegisteredTable):
            self._native = _rust.LazyFrame(registered=source._native)
        else:
            raise TypeError("source must be a Table or RegisteredTable")

    def __getitem__(self, label):
        if not isinstance(label, str):
            raise TypeError("column label must be text")
        return ColumnExpr(self._native.column(label))

    @property
    def geometry(self):
        """The selected logical geometry; missing/ambiguous selection fails at collect."""
        return ColumnExpr(self._native.geometry)

    def set_geometry(self, label):
        """Return a frame with this slot typed as Geometry, decoding source WKB lazily."""
        if not isinstance(label, str):
            raise TypeError("geometry label must be text")
        frame = object.__new__(LazyFrame)
        frame._native = self._native.set_geometry(label)
        return frame

    def select(self, columns=(), **named):
        """Project ordered labels, then named ColumnExpr values in keyword order."""
        if not isinstance(columns, (list, tuple)) or any(not isinstance(c, str) for c in columns):
            raise TypeError("columns must be a list or tuple of text labels")
        if any(not isinstance(value, ColumnExpr) for value in named.values()):
            raise TypeError("named values must be ColumnExpr values")
        frame = object.__new__(LazyFrame)
        frame._native = self._native.select(columns, [(name, value._native) for name, value in named.items()])
        return frame

    def filter(self, condition):
        """Keep only TRUE rows; False and NULL discard rows, preserving duplicates."""
        value = condition._native if isinstance(condition, ColumnExpr) else condition
        frame = object.__new__(LazyFrame)
        frame._native = self._native.filter(value)
        return frame

    def sjoin(self, right, *, how="inner", predicate="intersects", lsuffix="left", rsuffix="right"):
        """Join active geometries; retain left columns and right attributes as an unordered bag."""
        if not isinstance(self, LazyFrame) or not isinstance(right, LazyFrame):
            raise TypeError("left and right must be LazyFrame values")
        if any(not isinstance(value, str) for value in (how, predicate, lsuffix, rsuffix)):
            raise TypeError("join options must be text")
        frame = object.__new__(LazyFrame)
        frame._native = self._native.sjoin(right._native, how, predicate, lsuffix, rsuffix)
        return frame

    def groupby(self, keys, *, dropna=False, sort=False, as_index=False):
        """Retain NULL keys as ordinary columns; group order is unspecified."""
        return LazyGrouped(self._native.groupby(keys, dropna, sort, as_index))

    def collect(self, *, session=None, device=None, geometry_encoding="auto"):
        """Collect fresh into Result; registered roots require an explicit live Session."""
        from . import Result

        session = self._collection_session(session, device)
        return Result(self._native.collect(session._native, geometry_encoding))

    def collect_chunked(self, *, session=None, device=None, geometry_encoding="auto", chunk_read_limit=0):
        """Collect fresh into ChunkedResultReader; limits are GPU bytes, with one row minimum.

        The first chunk is computed before returning. Read/project-only and
        nonstreamable plans return one whole chunk that must fit in memory.
        Registered roots require an explicit live Session. Reader cancellation,
        failures and chunk/export ownership follow Session.sql_chunked.
        """
        from . import ChunkedResultReader, _check_chunk_read_limit

        _check_chunk_read_limit(chunk_read_limit)
        session = self._collection_session(session, device)
        return ChunkedResultReader(self._native.collect_chunked(
            session._native, geometry_encoding, chunk_read_limit))

    def _collection_session(self, session, device):
        from . import Session, _default

        if session is not None and not isinstance(session, Session):
            raise TypeError("session must be a Session or None")
        if device is not None:
            if isinstance(device, bool) or not isinstance(device, int):
                raise TypeError("device must be an int CUDA device ordinal or None")
            if device < 0 or device > 2**31 - 1:
                raise ValueError("device must be a CUDA device ordinal")
        if session is not None and device is not None:
            raise ValueError("device must be omitted when session is supplied")
        if session is None:
            if self._native.requires_session:
                raise ValueError("registered sources require an explicit live Session")
            session = _default(0 if device is None else device)
        if session.closed:
            raise ValueError("the session is closed")
        return session

    def __repr__(self):
        return repr(self._native)



class LazyGrouped:
    """Deferred keyed counts retaining the source dependency until collection."""

    __slots__ = ("_native",)

    def __init__(self, native):
        self._native = native

    def agg(self, **named):
        """Count non-NULL values with named (column_label, "count") tuples."""
        frame = object.__new__(LazyFrame)
        frame._native = self._native.agg(list(named.items()))
        return frame

    def size(self, *, name="rows"):
        """Count every occurrence, including duplicates and NULL values."""
        frame = object.__new__(LazyFrame)
        frame._native = self._native.size(name)
        return frame
