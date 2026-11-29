# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL and deferred dataframe access to cuGeo's Rust planner and native execution.

Table construction describes a source without opening it;
``Session.prepare_geometry`` builds a PreparedGeometry from one, whose
decoded geometry and index the session keeps across queries;
``table_from_arrow`` registers an Arrow producer or an earlier Result as a
source held on the GPU by one session. A Session owns
one native context on one CUDA device; ``cugeo.geometry.sql`` uses a default
session per device, created by its first call there, so importing
cugeo.geometry never initializes CUDA. SQL calls release the GIL while they
run. A Result keeps its native result, and so its session's context, on the
device until it is garbage collected; host rows and tables are copied from it
on request. A pickled or copied Result carries only the host rows.
``Session.sql_chunked`` reads a result in chunks, each a Result, through a
ChunkedResultReader.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import datetime
import json
import os
import sys
import threading
from types import MappingProxyType

from . import _rust

from ._build_identity import BuildComponent, BuildIdentity, CudaSdkIdentity, build_identity
from ._dataframe import ColumnExpr, LazyFrame, LazyGrouped
from ._eager import GeoDataFrame, GeoSeries, sjoin, sjoin_nearest

QueryError = _rust.QueryError
#: The cugeo-geometry-cudf status codes ``QueryError.native_status`` can hold, by name.
NATIVE_STATUS = MappingProxyType(dict(_rust.NATIVE_STATUS))
__version__ = "0.1.0"
__all__ = [
    "GeoDataFrame", "GeoSeries", "sjoin", "sjoin_nearest", "LazyFrame", "LazyGrouped", "ColumnExpr",
    "Table", "PreparedGeometry", "PreparedGeometryStats", "RegisteredTable", "Result",
    "ChunkedResultReader", "QueryError", "NATIVE_STATUS", "Session", "table_from_file",
    "scan_file", "read_file", "prepare_geometry", "table_from_arrow", "table_from_cudf", "sql", "sql_chunked",
    "BuildIdentity", "BuildComponent", "CudaSdkIdentity", "build_identity",
    "set_device_reserve_policy",
]


@dataclass(frozen=True, init=False)
class Table:
    """An immutable file source. Reader options are snapshotted as JSON.

    ``format`` is an optional reader hint, not a detected format. Detection and
    reader-option validation belong to Rust when a query opens the source.
    """

    path: str
    format: str | None
    _options_json: str = field(repr=False)

    def __init__(self, path, *, format=None, options=None):
        path = os.fspath(path)
        if not isinstance(path, str):
            raise TypeError("path must be text or a text PathLike")
        if not path or "\x00" in path:
            raise ValueError("path must be nonempty and contain no NUL")
        if format is not None:
            if not isinstance(format, str):
                raise TypeError("format must be text or None")
            if not format or "\x00" in format:
                raise ValueError("format must be nonempty and contain no NUL")
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("options must be a mapping or None")
        options = dict(options) if options is not None else {}
        if any(not isinstance(key, str) for key in options):
            raise TypeError("reader option names must be text")
        options_json = json.dumps(options, allow_nan=False)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "format", format)
        object.__setattr__(self, "_options_json", options_json)

    @property
    def options(self):
        """A fresh copy of the declared reader options."""
        return json.loads(self._options_json)


def table_from_file(path, *, format=None, options=None) -> Table:
    """Describe a file or dataset directory without reading or allocating it.

    Pass an explicit format for unconventional filenames. New readers become
    available through the same function when the shared IO layer supports them.
    """
    return Table(path, format=format, options=options)


def read_file(path, *, columns=None, geometry=None, active_geometry=None,
              format=None, options=None, session=None):
    """Read a file immediately into an eager GeoDataFrame.

    Source metadata declares geometry and selects its primary or sole column;
    otherwise supply geometry and active_geometry explicitly. Columns projects
    exact names and retains the active geometry. Source occurrences get a fresh
    cuDF RangeIndex; feature IDs remain attributes. The frame retains its data
    after source release; computations require its original open Session.
    See the input formats guide for reader options, profiles and errors.
    """
    source = Table(path, format=format, options=options)
    declarations = _geometry_declarations(geometry)
    if columns is not None:
        if isinstance(columns, (str, bytes)):
            raise TypeError("columns must be a sequence of column names or None")
        columns = list(columns)
        if any(not isinstance(name, str) for name in columns):
            raise TypeError("projected column names must be text")
        if len(set(columns)) != len(columns):
            raise ValueError("projected column names must be unique")
    if active_geometry is not None and not isinstance(active_geometry, str):
        raise TypeError("active_geometry must be text or None")
    if session is not None and not isinstance(session, Session):
        raise TypeError("session must be a Session or None")
    from ._eager import _require_eager_dependencies

    _require_eager_dependencies()
    session = _default(0) if session is None else session
    if session.closed:
        raise ValueError("the session is closed")
    native, active = session._native.read_file(
        json.dumps(_source_json(source), allow_nan=False), columns, declarations,
        isinstance(geometry, str), active_geometry)
    return GeoDataFrame.from_arrow(Result(native), geometry=None,
                                   active_geometry=active, index=None, session=session)


def scan_file(path, *, geometry, format=None, options=None) -> LazyFrame:
    """Describe a file with an explicit logical geometry slot; defer IO and decode."""
    return LazyFrame(table_from_file(path, format=format, options=options)).set_geometry(geometry)


@dataclass(frozen=True)
class PreparedGeometryStats:
    """What a session retains for a PreparedGeometry, and its counters.

    ``materialized`` says whether the session holds decoded geometry for the
    object now: False until a query read and decoded the geometry column
    whole for it, and after its geometry was evicted. ``decodes`` counts the
    loads that read and decoded the column for the object (1, and one more
    for each decode after an eviction), ``geometry_hits`` the loads that used
    the retained geometry instead, and ``geometry_evictions`` the retained
    geometries released for a query that needed the device memory.
    ``index_preparations`` counts the region
    indexes prepared and retained for it, ``index_hits`` the queries that
    used a retained index instead of preparing one, and
    ``index_evictions`` the retained indexes released under memory
    pressure. ``geometry_device_bytes`` and ``index_device_bytes`` are the
    GPU bytes of the retained geometry and index (0 without one), counted
    in the session's device memory; ``index_retained`` says whether an
    index is retained. ``row_count`` and ``file_count`` are the source's
    rows and files.

    ``decodes``, ``geometry_hits`` and ``geometry_evictions`` count over the
    object's whole life. Every other field describes the decoded geometry
    held now: while ``materialized`` is False, before the first decode or
    after an eviction, they read 0 or False, and after a decode that follows
    an eviction the index counters start again from 0.
    """

    materialized: bool
    decodes: int
    geometry_hits: int
    geometry_evictions: int
    row_count: int
    file_count: int
    geometry_device_bytes: int
    index_device_bytes: int
    index_retained: bool
    index_preparations: int
    index_hits: int
    index_evictions: int


class PreparedGeometry:
    """One geometry column of a Parquet Table, prepared by
    ``Session.prepare_geometry`` and held by that session across queries.

    Bind it in ``tables`` like a Table: the relation reads the Table's
    file, and the first query that reads the geometry column whole decodes
    it once for the object; later queries use that geometry and the region
    index built over it instead of reading, decoding and indexing the column
    again. Other columns are read from the file by every query. Results are
    the same as with the Table.

    The object is its own identity: preparing the same Table twice gives two
    objects, which share nothing. Only queries of its session read it;
    another session's query raises QueryError (``stage`` ``"input_load"``).
    Its retained state is freed by ``release()``, by garbage collection of
    the object, or when the session is closed; Results read from it stay
    valid. A query naming a released object raises ValueError; one naming
    an object of a closed session raises ValueError for the closed session.

    Once a query decoded the column, a change to any of the source's files
    (device, inode, size, modification or status-change time) makes every
    later query naming the object raise QueryError with ``native_status``
    ``NATIVE_STATUS["IO_ERROR"]``; prepare the Table again to read the
    changed file. A write that keeps all of these goes undetected.
    """

    __slots__ = ("_native", "_table", "_geometry", "_device")

    def __init__(self, native, table, geometry, device):
        self._native = native
        self._table = table
        self._geometry = geometry
        self._device = device

    @property
    def table(self) -> Table:
        """The Table the object was prepared from."""
        return self._table

    @property
    def geometry(self) -> str:
        """The prepared geometry column."""
        return self._geometry

    @property
    def device(self) -> int:
        """The CUDA device ordinal of the object's session."""
        return self._device

    def stats(self):
        """A PreparedGeometryStats, or None once the object is released or
        its session's native context is gone. Does not wait for a running
        query."""
        stats = self._native.stats()
        return None if stats is None else PreparedGeometryStats(**stats)

    def release(self):
        """Free the retained geometry and index now; a running query keeps
        what it uses until it returns."""
        self._native.release()

    def __repr__(self):
        return (f"PreparedGeometry(table={self._table!r}, geometry={self._geometry!r}, "
                f"device={self._device})")


class RegisteredTable:
    """A source registered in one Session by ``Session.table_from_arrow``,
    held on that session's device in cuGeo's column layouts.

    Only queries of the registering session read it; another session's
    query raises QueryError (``native_status`` ``CONTEXT_MISMATCH``). It
    stays valid after its session closes and after every Result read from
    it is released, and Results read from it stay valid after it is
    released. ``release()`` drops its GPU memory now; a later query naming
    it raises ValueError.

    It is also a prepared geometry object: the first query that decodes one
    of its geometry columns keeps the decoded geometry for the table, and
    later queries use it, and the region index built over it, instead of
    decoding and indexing the column again. Results are the same. No change
    detection applies: a borrowed producer buffer must not be written while
    the table is alive.
    """

    __slots__ = ("_native",)

    def __init__(self, native):
        self._native = native

    @property
    def device(self) -> int:
        return self._native.device

    @property
    def row_count(self) -> int:
        return self._native.row_count

    def __len__(self):
        return self._native.row_count

    @property
    def owned_device_bytes(self) -> int:
        """GPU bytes the registration allocated: uploaded, normalized and
        copied columns. Borrowed producer buffers and geometry kept decoded
        are not counted."""
        return self._native.owned_device_bytes

    def stats(self):
        """A dict of geometry column name to PreparedGeometryStats for each
        column the table keeps decoded (a planar XY native GeoArrow column,
        with decodes 0) and each column a query decoded at least once (a
        column whose decodes all failed is not listed), or None once the table is released or its
        session is closed. Does not wait for a running query."""
        stats = self._native.stats()
        if stats is None:
            return None
        return {column: PreparedGeometryStats(**values) for column, values in stats.items()}

    def release(self):
        """Drop this table's GPU memory now; running queries keep it until
        they return."""
        self._native.release()

    def __repr__(self):
        return (f"RegisteredTable(device={self.device}, rows={self.row_count}, "
                f"owned_device_bytes={self.owned_device_bytes})")


def _geometry_declarations(geometry):
    """(name, encoding) pairs from ``geometry``: None, a column name (WKB),
    or a mapping of column names to ``"wkb"`` or ``"ewkb"``."""
    if geometry is None:
        return []
    if isinstance(geometry, str):
        geometry = {geometry: "wkb"}
    if not isinstance(geometry, Mapping):
        raise TypeError("geometry must be None, a column name, or a mapping of column "
                        "names to \"wkb\" or \"ewkb\"")
    declarations = []
    for name, encoding in geometry.items():
        if not isinstance(name, str) or not isinstance(encoding, str):
            raise TypeError("geometry column names and encodings must be text")
        if encoding.lower() not in ("wkb", "ewkb"):
            raise ValueError(f"geometry encoding must be \"wkb\" or \"ewkb\", not {encoding!r}")
        declarations.append((name, encoding.lower()))
    return declarations


def _pandas_labels(columns):
    if len(set(columns)) != len(columns):
        raise ValueError("duplicate column names are ambiguous as pandas column labels")


def _pandas_frame(table):
    import pandas

    frame = table.to_pandas(types_mapper=pandas.ArrowDtype)
    frame.attrs["arrow_field_metadata"] = {
        field.name: {key.decode(): value.decode()
                     for key, value in (field.metadata or {}).items()}
        for field in table.schema
    }
    return frame


class Result:
    """A query result held on the GPU, with its schema read without copying.

    ``columns``, ``types``, ``type_metadata``, ``schema`` and ``len()`` read
    the result's schema and row count; they copy no data. ``rows`` copies the
    result to host memory once, on first access. ``to_arrow()`` and
    ``__arrow_c_stream__`` give an independently owned columnar host table;
    ``__arrow_c_device_array__``, ``__arrow_c_device_stream__`` and
    ``export(stream=...)`` give the GPU columns through the Arrow C Device
    interface. A Result stays usable after its session is closed; its GPU
    memory, and its session's native context, stay allocated until the
    Result and every export taken from it are released. Pickling or copying
    a Result gives one that carries only the host rows.
    """

    __slots__ = ("_device", "_host", "_rows", "_columns", "_types", "_type_metadata", "_len")

    def __init__(self, device):
        self._device = device
        self._host = None
        self._rows = None
        self._columns = tuple(device.columns)
        self._types = tuple(device.types)
        self._type_metadata = tuple(device.type_metadata)
        self._len = device.row_count

    @classmethod
    def _from_rows(cls, columns, types, rows, type_metadata):
        result = cls.__new__(cls)
        result._device = None
        result._host = None
        result._rows = tuple(rows)
        result._columns = tuple(columns)
        result._types = tuple(types)
        result._type_metadata = tuple(type_metadata)
        result._len = len(result._rows)
        return result

    @property
    def columns(self):
        """Column names in SQL output order; duplicates are preserved."""
        return self._columns

    @property
    def types(self):
        """PostgreSQL type names, such as ``"bigint"`` or ``"text"``."""
        return self._types

    @property
    def type_metadata(self):
        """Each column's full type and nullability, as dictionaries."""
        return self._type_metadata

    @property
    def schema(self):
        return tuple(zip(self._columns, self._types))

    @property
    def rows(self):
        """Row tuples, converted once from the host table.

        NULL is None; bytea and geometry are bytes (geometry as its
        ``geometry_encoding`` publishes it, native GeoArrow as ISO WKB);
        exact numeric values are lossless text; timestamps and intervals are
        integer ticks in the unit ``type_metadata`` names; dates are integer
        days.
        """
        if self._rows is None:
            self._rows = self._host_table().rows()
        return self._rows

    def __len__(self):
        return self._len

    def __iter__(self):
        return iter(self.rows)

    def __eq__(self, other):
        if not isinstance(other, Result):
            return NotImplemented
        return (self.columns, self.types, self.type_metadata, self.rows) == (
            other.columns, other.types, other.type_metadata, other.rows
        )

    __hash__ = None

    def __repr__(self):
        return f"Result(columns={self._columns!r}, types={self._types!r}, rows={self._len})"

    def __reduce__(self):
        return (
            Result._from_rows,
            (self.columns, self.types, self.rows, self.type_metadata),
        )

    def _native(self):
        if self._device is None:
            raise ValueError("this Result carries host rows only; it has no native result")
        return self._device

    def _host_table(self):
        if self._host is None:
            self._host = self._native().host_table()
        return self._host

    def __arrow_c_schema__(self):
        """A fresh ``arrow_schema`` capsule: the schema of the GPU columns.

        The schema is copied from native result metadata without allocating
        GPU buffers or events. The capsule owns its host schema copy."""
        return self._native().schema_capsule()

    def __arrow_c_device_array__(self, requested_schema=None, **kwargs):
        """Fresh ``arrow_schema`` and ``arrow_device_array`` capsules of an
        unbound export: wait on the array's ``sync_event`` before reading,
        and finish every read before releasing it. ``requested_schema`` is
        not applied: the export performs no casts."""
        _rust.check_capsule_kwargs(**kwargs)
        return self._native().device_array_capsules()

    def __arrow_c_device_stream__(self, requested_schema=None, **kwargs):
        """A fresh ``arrow_device_array_stream`` capsule with one batch, an
        unbound export as in ``__arrow_c_device_array__``."""
        _rust.check_capsule_kwargs(**kwargs)
        return self._native().device_stream_capsule()

    def __arrow_c_stream__(self, requested_schema=None):
        """A fresh ``arrow_array_stream`` capsule over the host table."""
        return self._host_table().__arrow_c_stream__(requested_schema)

    def export(self, *, stream):
        """Export the GPU columns bound to ``stream``: an int CUDA stream
        handle or an object with ``__cuda_stream__``, of the result's device.

        ``stream`` waits for the result before this returns, and releasing
        the array synchronizes it; ``stream`` must stay valid until then.
        Returns an object whose ``__arrow_c_device_array__`` hands over the
        capsules once."""
        return _BoundExport(*self._native().device_array_capsules(stream))

    def to_arrow(self):
        """The result as a ``pyarrow.Table`` in host memory, independent of
        this Result and its session. Requires pyarrow."""
        import pyarrow

        return pyarrow.RecordBatchReader.from_stream(self._host_table()).read_all()

    def to_pandas(self):
        """The result as a ``pandas.DataFrame`` of ``pandas.ArrowDtype``
        columns, which keep every value and NULL.
        ``frame.attrs["arrow_field_metadata"]`` maps each column name to its
        Arrow field metadata as text keys and values, which tells geometry
        (``spatial-cudf.geometry-encoding`` for EWKB, ``ARROW:extension:name``
        for ``geoarrow.wkb`` and native GeoArrow) from bytea and
        arbitrary-precision numeric (``spatial-cudf.logical-type``) from
        text. Duplicate column names raise ValueError. Requires pandas and
        pyarrow."""
        _pandas_labels(self.columns)
        return _pandas_frame(self.to_arrow())

    def to_geopandas(self, geometry=None):
        """Copy retained planar XY Geometry outputs into a host GeoDataFrame.

        Infer the sole typed Geometry output or select its exact text label.
        Every Geometry output must have no CRS and a qualified publication
        layout. Attributes keep ArrowDtype and Arrow field metadata; the index
        is a fresh RangeIndex. Requires the ``geopandas`` optional extra.

        Non-text selectors raise TypeError. Invalid selection, duplicate labels
        and copied host-row Results raise ValueError. Unsupported consumers or
        geometry profiles raise QueryError with missing_capability/export/frontend.
        Arrow allocation/capacity failures raise resource_limit/export/frontend
        QueryError, preserving the cause; ordinary MemoryError propagates.
        """
        ordinal = self._native().geometry_output(geometry)
        _pandas_labels(self.columns)
        from ._geopandas import convert

        return convert(self, ordinal)

    def to_cudf(self):
        """The result as a ``cudf.DataFrame`` on the GPU, imported through
        the Arrow C Device interface. Requires cudf, imported on first use.

        A result cuDF cannot hold without changing a column's meaning raises
        QueryError (``refusal_class`` ``"missing_capability"``, ``stage``
        ``"export"``, ``layer`` ``"frontend"``) before cudf is imported: a
        bytea, geometry or arbitrary-precision numeric column, or duplicate
        column names.

        The frame's columns hold the result until cuDF releases the array it
        imported, which also releases the export's schema. The export is
        bound to the CUDA legacy default stream: cuDF's default stream, legacy
        or per-thread (``CUDF_PER_THREAD_STREAM``), waits for the result, and
        the release synchronizes the legacy default stream, and with it every
        blocking stream, before cuGeo frees the columns. A read of the frame
        on a non-blocking stream must finish before the frame is dropped."""
        if len(set(self.columns)) != len(self.columns):
            raise _missing_capability(
                "to_cudf: duplicate column names; cudf.DataFrame keeps one column per label")
        refused = [f"{name} ({type_name})" for name, type_name, metadata in zip(
            self.columns, self.types, self.type_metadata)
            if metadata["data"]["kind"] in _CUDF_UNREPRESENTED]
        if refused:
            raise _missing_capability(
                "to_cudf: cuDF has no representation that keeps these columns' meaning: "
                + ", ".join(refused))
        import cudf
        import pylibcudf

        # libcudf's arrow_array_container never releases the schema it moves
        # in (https://github.com/rapidsai/cudf/blob/v26.10.02/cpp/src/interop/arrow_data_structures.cpp);
        # the lent schema leaves its release to the array. Remove the lending
        # once the pinned libcudf releases that schema.
        export = _BoundExport(*self._native().device_array_capsules(
            _CU_STREAM_LEGACY, lend_schema=True))
        table = pylibcudf.Table.from_arrow(export)
        return cudf.DataFrame.from_pylibcudf(table, metadata={"columns": list(self.columns)})


class ChunkedResultReader:
    """A query result read in chunks, after libcudf's chunked readers.

    ``has_next()`` tells whether a chunk is left and ``read_chunk()``
    returns it as a Result; iteration yields the chunks in order. Every
    chunk has the reader's ``columns``, ``types``, ``type_metadata`` and
    Arrow schema, and stays valid after the reader is closed. An unordered
    result's chunks hold its rows as a multiset; an ORDER BY result's
    chunks hold its rows in order. When ``streamed`` is true each chunk
    holds at least one row, or the one chunk holds none for an empty
    result. Otherwise the whole result is the one chunk and must fit in GPU
    memory: the plan does not stream its result, or cuGeo reads an input in
    chunks or in partitions to fit GPU memory.

    The reader runs the query's remaining work only inside ``has_next()``
    and ``read_chunk()`` (``has_next()`` computes the next chunk), on its
    session's native context and under its session's lock, with the GIL
    released. Chunks the caller holds count against the session's GPU
    memory: when another chunk does not fit beside them the read raises
    QueryError with ``refusal_class`` ``"resource_limit"``. A failed read
    ends the reader: each later read raises the same failure. A
    KeyboardInterrupt from a Python ``memory_resource`` during a read does
    not: the read raises it, and the next read returns the chunk it
    computed.
    ``close()``, leaving a ``with`` block or garbage collection cancels the
    work not yet done; chunks already read stay valid.
    """

    __slots__ = ("_native", "__weakref__")

    def __init__(self, native):
        self._native = native

    @property
    def columns(self):
        """Column names in SQL output order; duplicates are preserved."""
        return tuple(self._native.columns)

    @property
    def types(self):
        """PostgreSQL type names, such as ``"bigint"`` or ``"text"``."""
        return tuple(self._native.types)

    @property
    def type_metadata(self):
        """Each column's full type and nullability, as dictionaries."""
        return tuple(self._native.type_metadata)

    @property
    def schema(self):
        return tuple(zip(self.columns, self.types))

    @property
    def streamed(self) -> bool:
        """Whether the chunks come from a result stream rather than one
        whole result."""
        return self._native.streamed

    @property
    def closed(self) -> bool:
        """Whether ``close()`` ran or ``__arrow_c_device_stream__`` took the
        chunks."""
        return self._native.closed

    def has_next(self) -> bool:
        """Whether a chunk is left to read; False once closed."""
        return self._native.has_next()

    def read_chunk(self) -> Result:
        """The next chunk. Raises ValueError when no chunk is left or the
        reader is closed."""
        chunk = self._native.read_chunk()
        if chunk is None:
            raise ValueError("no chunk is left to read")
        return Result(chunk)

    def __iter__(self):
        return self

    def __next__(self) -> Result:
        chunk = self._native.read_chunk()
        if chunk is None:
            raise StopIteration
        return Result(chunk)

    def close(self):
        """Cancel the work not yet done. Chunks already read stay valid."""
        self._native.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return (f"ChunkedResultReader(columns={self.columns!r}, types={self.types!r}, "
                f"streamed={self.streamed!r}, closed={self.closed!r})")

    def __arrow_c_schema__(self):
        """A fresh ``arrow_schema`` capsule of every chunk's GPU columns.
        A closed reader raises ValueError."""
        return self._native.schema_capsule()

    def __arrow_c_device_stream__(self, requested_schema=None, **kwargs):
        """A fresh ``arrow_device_array_stream`` capsule over the chunks not
        yet read, each an unbound export as in
        ``Result.__arrow_c_device_array__``. It takes the chunks: the reader
        is closed afterwards and a second call raises ValueError. Each
        ``get_next`` reads and exports one chunk on the calling thread; a
        failed read or export returns ``EIO``, with the failure's message
        from ``get_last_error``, and ends the stream: every later
        ``get_next`` returns ``EIO`` with the same message.
        ``requested_schema`` is not applied: the export
        performs no casts."""
        _rust.check_capsule_kwargs(**kwargs)
        return self._native.device_stream_capsule()


#: Column kinds whose meaning a cuDF column cannot carry: libcudf imports no
#: Arrow binary (bytea, WKB geometry) and no extension type (GeoArrow
#: geometry), and an arbitrary-precision NUMERIC, exported as decimal text,
#: would arrive as plain strings.
_CUDF_UNREPRESENTED = frozenset({"Binary", "Geometry", "Numeric"})
# cuda.h's CU_STREAM_LEGACY handle: a context's legacy default stream.
_CU_STREAM_LEGACY = 1


def _missing_capability(message):
    return _rust.missing_capability_error(message)


class _BoundExport:
    """Capsules of one export, handed over once."""

    __slots__ = ("_capsules",)

    def __init__(self, schema, array):
        self._capsules = (schema, array)

    def __arrow_c_device_array__(self, requested_schema=None, **kwargs):
        _rust.check_capsule_kwargs(**kwargs)
        capsules, self._capsules = self._capsules, None
        if capsules is None:
            raise ValueError("this bound export was already consumed")
        return capsules


def _source_json(table):
    return {"path": table.path, "format": table.format, "options": table.options}


def _sources_json(tables):
    """The file sources of ``tables`` as JSON, its prepared geometry objects
    and its registered tables, each as (schema, name, native object) triples."""
    if not isinstance(tables, Mapping):
        raise TypeError("tables must be a mapping of SQL names to Table, "
                        "PreparedGeometry or RegisteredTable objects")
    if not tables:
        raise ValueError("supply at least one table")
    sources = []
    prepared = []
    registered = []
    for name, table in tables.items():
        if isinstance(name, str):
            schema, relation = "public", name
        elif (
            isinstance(name, tuple)
            and len(name) == 2
            and all(isinstance(part, str) for part in name)
        ):
            schema, relation = name
        else:
            raise TypeError("table names must be text or (schema, name) text tuples")
        if isinstance(table, PreparedGeometry):
            prepared.append((schema, relation, table._native))
            continue
        if isinstance(table, RegisteredTable):
            registered.append((schema, relation, table._native))
            continue
        if not isinstance(table, Table):
            raise TypeError("table values must be cugeo.geometry.Table, "
                            "PreparedGeometry or RegisteredTable objects")
        sources.append({"schema": schema, "name": relation, "source": _source_json(table)})
    return json.dumps(sources, allow_nan=False), prepared, registered


def _check_chunk_read_limit(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("chunk_read_limit must be an int number of bytes")
    if value < 0:
        raise ValueError("chunk_read_limit must not be negative")


#: The type of a PyCapsule (types.CapsuleType from Python 3.13).
_CAPSULE = type(datetime.datetime_CAPI)


class _CudaStream:
    __slots__ = ("handle",)

    def __init__(self, handle):
        self.handle = handle

    def __cuda_stream__(self):
        return (0, self.handle)


def _rmm_memory_resource():
    """rmm's DeviceMemoryResource base type, or None when rmm is not loaded,
    in which case no object is an RMM resource."""
    mr = sys.modules.get("rmm.mr")
    return None if mr is None else mr.DeviceMemoryResource


def _rmm_pool_reserve(resource, lent):
    """The bytes an RMM chain over a PoolMemoryResource can still lend from
    the pool's reserve, or None for a chain without a pool. The first
    statistics, tracking or limiting adaptor above the pool counts what is
    lent; without one, ``lent`` (what the session holds) does. A limiting
    adaptor above the pool caps the result. Other users of the pool not
    counted by an adaptor make this an overstatement, which costs a refused
    allocation, not correctness."""
    import rmm.mr as mr

    counted = None
    cap = None
    while True:
        if isinstance(resource, mr.PoolMemoryResource):
            free = max(resource.pool_size() - (lent if counted is None else counted), 0)
            return free if cap is None else min(free, cap)
        if isinstance(resource, mr.StatisticsResourceAdaptor):
            if counted is None:
                counted = resource.allocation_counts.current_bytes
        elif isinstance(resource, mr.LimitingResourceAdaptor):
            allocated = resource.get_allocated_bytes()
            if counted is None:
                counted = allocated
            room = max(resource.get_allocation_limit() - allocated, 0)
            cap = room if cap is None else min(cap, room)
        elif isinstance(resource, mr.TrackingResourceAdaptor):
            if counted is None:
                counted = resource.get_allocated_bytes()
        elif not isinstance(resource, mr.UpstreamResourceAdaptor):
            return None
        resource = resource.get_upstream()


class _DeviceResource:
    """The native allocator protocol over a Session's ``memory_resource``:
    ``allocate(nbytes, alignment, stream)`` returns a pointer, or 0 to
    refuse, ``deallocate(pointer, nbytes, alignment, stream)``, with
    ``stream`` a CUstream handle as an int, and ``available_bytes()``, the
    bytes the resource can still lend from device memory it holds unlent,
    or None when it cannot say."""

    _ALIGNMENT = 256

    def __init__(self, resource):
        for name in ("allocate", "deallocate"):
            if not callable(getattr(resource, name, None)):
                raise TypeError(f"memory_resource needs a callable {name}")
        self._resource = resource
        self._stream_type = _CudaStream
        self._rmm = False
        rmm_resource = _rmm_memory_resource()
        if rmm_resource is not None and isinstance(resource, rmm_resource):
            from rmm.pylibrmm.stream import Stream

            self._stream_type = lambda handle: Stream(_CudaStream(handle))
            self._rmm = True
        self._streams = {}
        self._lent = 0
        self._lent_lock = threading.Lock()

    def _stream(self, handle):
        stream = self._streams.get(handle)
        if stream is None:
            stream = self._streams.setdefault(handle, self._stream_type(handle))
        return stream

    def allocate(self, nbytes, alignment, stream):
        if alignment > self._ALIGNMENT:
            raise ValueError(f"cuGeo asked memory_resource for {alignment}-byte alignment")
        stream = self._stream(stream)
        pointer = self._resource.allocate(nbytes, stream)
        if pointer % alignment:
            self._resource.deallocate(pointer, nbytes, stream)
            raise ValueError(f"memory_resource returned {pointer:#x}, not {alignment}-byte aligned")
        with self._lent_lock:
            self._lent += nbytes
        return pointer

    def deallocate(self, pointer, nbytes, alignment, stream):
        with self._lent_lock:
            self._lent -= nbytes
        self._resource.deallocate(pointer, nbytes, self._stream(stream))

    def available_bytes(self):
        if self._rmm:
            return _rmm_pool_reserve(self._resource, self._lent)
        report = getattr(self._resource, "available_bytes", None)
        return report() if callable(report) else None


class Session:
    """Query state for one CUDA device: one cuGeo native context.

    Creating a session reads the native bootstrap (``CUGEO_GEOMETRY_CUDF_LIBRARY``
    and the optional backend digest pin) without touching CUDA. The first
    query creates the session's native context, on the device's primary
    CUDA context, and every query runs in it. Without
    ``device_memory_limit`` each query sizes its GPU budget from the
    device's free memory when it starts; with one, the first query sizes
    the context's budget once (free memory then, capped by the limit) and
    every Result stays charged to it until the Result and its exports are
    released. Calls on one session serialize; other sessions run
    independently.

    On an integrated device, whose GPU memory is the host's, the native
    context also has a bound read when it is created: the device's
    allocatable memory less a host reserve of max(total / 8, 2 GiB), at least
    1 GiB (``backends/cudf/contracts/device-memory.md``). With or
    without ``device_memory_limit``, it caps the GPU memory the context takes
    beyond the reserve its memory pool already holds (the process pool's, or
    what a caller's allocator reports available). A lending allocation that
    the pool serves by growing instead can still pass the bound ("Integrated
    devices" in that contract).

    ``device_memory_limit`` (bytes, ``None`` for none) bounds the GPU memory
    of the session's live results and the running query together; a limit
    below the native minimum raises ValueError. A query that runs out of GPU
    memory raises QueryError with ``refusal_class`` ``"resource_limit"`` and
    ``retained_device_bytes`` naming what live results hold.

    ``memory_resource`` (``None`` for cuGeo's process device pool) supplies
    every GPU byte the session allocates instead: query working memory,
    Results and their device exports. It is a ``cugeo_device_allocator``
    capsule, an RMM ``DeviceMemoryResource`` for the session's device, or
    any object whose ``allocate(nbytes, stream)`` returns a device pointer as
    an int and whose ``deallocate(pointer, nbytes, stream)`` frees it, in
    stream order on ``stream``, an object with ``__cuda_stream__``. Its
    memory is device memory on the session's device, not managed memory.
    The accounting, ``device_memory_limit`` and ``retained_device_bytes``
    stay the session's. A refused allocation makes the query spill, retry
    smaller or raise the ``"resource_limit"`` QueryError as on an exhausted
    device. A block handed to the resource to free is no longer the
    session's. Query budgets count the device's free memory plus the bytes
    the resource reports it can still lend from memory it holds; without a
    report, memory the resource holds unlent counts as used, and a resource
    holding most of the device leaves queries little room. The session holds
    the resource until it is closed or collected, and its Results and their
    exports hold it until they are released; the last of them to go releases
    it once every block it lent is freed.

    A ``cugeo_device_allocator`` capsule (a PyCapsule of that name) needs no
    Python package and no RMM release. It points to the C struct::

        typedef struct {
            size_t struct_size; /* sizeof this struct, or more */
            void *state;
            void *(*allocate)(void *state, size_t bytes, size_t alignment,
                              void *stream);
            void (*deallocate)(void *state, void *pointer, size_t bytes,
                               size_t alignment, void *stream);
            int (*available)(void *state, size_t *bytes); /* or NULL */
        } cugeo_device_allocator;

    ``allocate`` returns ``bytes`` (nonzero) aligned to ``alignment`` (a
    power of two), usable in stream order on ``stream`` (a ``CUstream``;
    NULL is the legacy default stream), or NULL to refuse; a block off that
    alignment is handed back to ``deallocate`` and refuses. ``deallocate``
    frees a block ``allocate`` returned, with its ``bytes`` and
    ``alignment``, in stream order on ``stream``. ``available``, when not
    NULL, stores the bytes ``allocate`` can still lend from memory it holds
    unlent and returns 0; another return reports nothing. cuGeo calls them
    from its own threads, concurrently, without the GIL; they must not call
    into cuGeo. The session copies the struct when it is created and holds a
    reference to the capsule until it releases the resource as above, so the
    capsule's destructor, which frees ``state``, runs after every block was
    freed. A capsule of another name raises TypeError; a ``struct_size``
    below the struct's or a NULL ``allocate`` or ``deallocate`` raises
    ValueError.

    A Python resource's memory must be 256-byte aligned. Its calls come
    from cuGeo's threads, concurrently, and take the GIL. MemoryError
    refuses an allocation; another exception does the same and is reported
    through ``sys.unraisablehook``, except KeyboardInterrupt, which the
    session call or Result call that was running raises again on its own
    thread once its native work ends (an interrupt raised while garbage
    collection released memory is raised by the next such call), whatever
    the SIGINT handler. A block handed to ``deallocate`` is no longer the
    session's even when the call raises. Its report of what it can still
    lend is, for an RMM chain over a ``PoolMemoryResource``, the pool's size
    less what a statistics, tracking or limiting adaptor above it (else the
    session) counts as lent; for another object, what its optional
    ``available_bytes()`` returns (an int, or None).

    An RMM resource needs the ``rmm`` package of the librmm series the
    native image was built against (``build_identity().component("rmm")``):
    a process loads one ``librmm.so``, the first loaded. When an ``rmm`` of
    another series loaded it first, the image cannot load, and the first
    query of every session raises QueryError with ``refusal_class``
    ``"missing_capability"`` and ``conflicting_library`` ``"librmm.so"``
    before any allocation. When the image loaded first, ``import rmm`` of
    another series raises ImportError in rmm. A ``cugeo_device_allocator``
    capsule depends on no RMM series.

    ``decimal_width`` selects the Arrow type of every Result's Decimal
    columns, in its schema, device and host exports. ``"precision"`` (the
    default) exports a Decimal of precision 1 to 18 as decimal64, its GPU
    storage itself, and one of precision 19 to 38 as decimal128.
    ``"decimal128"`` exports every Decimal as decimal128, for consumers that
    read only decimal128: a device export copies a Decimal of precision up
    to 18 into decimal128 GPU memory of its own, 16 bytes a row, admitted
    against the context's device memory like the export's other buffers
    (an export that does not fit raises QueryError) and freed with the
    export. A numeric without a declared precision is text either way.
    Another value raises ValueError.

    ``device_reserve`` (``None`` for none) grows cuGeo's process device pool
    ahead of the session's queries on an integrated device, whose pool
    otherwise grows page by page as a query allocates: an int of bytes from
    1 to 2**64 - 1, or ``"limit"`` for the context's limit in force (the
    smaller of ``device_memory_limit`` and the integrated bound). The growth
    is capped at that limit and made each time the session opens its native
    context, before its first query reads input. It does nothing on a
    discrete device or with a ``memory_resource``. A growth the device
    refuses is trimmed back, and the queries grow the pool on demand as
    without the option. The memory is the process's, not the session's:
    under the default reserve policy (``set_device_reserve_policy("release")``)
    the pool keeps it for the next query and the queries that follow it
    within one second of each other, and returns it to the device once the
    process has run no query in a session without a ``memory_resource`` for
    one second, or when a session's native
    context is destroyed; under ``"retain"`` it stays for later queries, out
    of the memory the rest of the system sees free. ``device_reservation``
    reports what the last growth did. A bool or other type raises TypeError, and an
    int outside 1 to 2**64 - 1 or another string raises ValueError.

    ``close()``, or leaving a ``with`` block, refuses further queries with
    ValueError and drops the session's hold on its context and its
    ``memory_resource``. Results keep the context: it is freed when the
    session is closed and its last result is released, so a Result read
    after ``with`` ends still works.
    """

    def __init__(self, device=0, *, device_memory_limit=None, memory_resource=None,
                 decimal_width="precision", device_reserve=None):
        if isinstance(device, bool) or not isinstance(device, int):
            raise TypeError("device must be an int CUDA device ordinal")
        if device_memory_limit is None:
            limit = 0
        elif isinstance(device_memory_limit, bool) or not isinstance(device_memory_limit, int):
            raise TypeError("device_memory_limit must be an int number of bytes or None")
        elif device_memory_limit <= 0:
            raise ValueError("device_memory_limit must be positive")
        else:
            limit = device_memory_limit
        if decimal_width not in ("precision", "decimal128"):
            raise ValueError("decimal_width must be 'precision' or 'decimal128'")
        if memory_resource is None or isinstance(memory_resource, _CAPSULE):
            resource = memory_resource
        else:
            resource = _DeviceResource(memory_resource)
        self._native = _rust.Session(device, limit, resource, decimal_width, device_reserve)
        self._decimal_width = decimal_width

    @property
    def device(self) -> int:
        return self._native.device

    @property
    def decimal_width(self) -> str:
        return self._decimal_width

    @property
    def closed(self) -> bool:
        return self._native.closed

    @property
    def retained_device_bytes(self) -> int:
        """Device bytes held by this session's live results; does not wait
        for a running query."""
        return self._native.retained_device_bytes

    @property
    def device_reservation(self) -> dict | None:
        """What ``device_reserve`` did when the session last opened its
        native context, or None: until the context opens (at the first
        ``sql``, ``sql_chunked``, ``prepare_geometry``, ``table_from_arrow``
        or ``table_from_cudf``), without ``device_reserve``, or when the
        native call failed (its error then went to stderr and the queries
        ran on).

        Keys: ``outcome`` (``"reserved"``; ``"not_applicable"`` on a
        discrete device or with a ``memory_resource``, nothing reserved;
        ``"refused"``, the growth trimmed back), ``requested_bytes`` (the
        int, or 2**64 - 1 for ``"limit"``), ``target_bytes`` (the request
        capped at the limit in force; 0 when not applicable),
        ``reserve_before_bytes`` and ``reserve_after_bytes`` (the process
        pool's free reserve around the growth), ``elapsed_ms`` and
        ``cuda_status`` (the refused allocation's CUresult, else 0). Waits
        for a running query."""
        return self._native.device_reservation

    def close(self):
        """Refuse further queries and drop the session's hold on its native
        context. Live results stay valid."""
        self._native.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def sql(self, text: str, *, tables: Mapping, geometry_encoding: str = "auto") -> Result:
        """Execute supported SQL against explicitly named Table,
        PreparedGeometry or RegisteredTable sources.

        Table names are exact catalog identifiers: use a string for a name
        in public, or a (schema, name) tuple. Quote mixed-case names in SQL.
        Unsupported SQL and IO failures raise QueryError.

        ``geometry_encoding`` chooses how each geometry column is published.
        ``"wkb"`` and ``"ewkb"`` choose from the query's planned types, never
        from its rows. GeoArrow names a column's CRS when that CRS is
        absent, carries no value, or is a catalog SRID; native GeoArrow and
        ``geoarrow.wkb`` then carry ``{"crs": "<srid>", "crs_type": "srid"}``
        as Arrow extension metadata for an SRID and ``{}`` otherwise. It also
        names the CRS of a column whose rows decide it (one-argument
        ``ST_GeomFromWKB``, which keeps each record's EWKB SRID): the
        metadata names the one SRID the column's rows carry, and rows of
        different SRIDs raise QueryError with ``refusal_class``
        ``"missing_capability"``.

        - ``"auto"``: each row keeps its geometry type. Native GeoArrow
          (``geoarrow.point`` through ``geoarrow.multipolygon``) for a
          column whose CRS GeoArrow names and the plan proves to be one
          geometry type at one dimension. For one the plan proves LineString or MultiLineString
          (Polygon or MultiPolygon) at one dimension, the Multi type only
          when the published rows' family mask proves no row is a
          LineString (Polygon), ``geoarrow.wkb`` otherwise; the mask is
          conservative, so NULL rows (a LEFT JOIN's, say) or a constant can
          fall back to ``geoarrow.wkb`` though no row would change type.
          ``geoarrow.wkb`` (ISO WKB) for any other column whose CRS GeoArrow
          names, EWKB otherwise.
        - ``"geoarrow"``: native GeoArrow. A column the plan admits several
          types for, or whose CRS GeoArrow does not name, raises QueryError
          with ``refusal_class`` ``"missing_capability"``; a per-value CRS
          ``"unsupported_meaning"``. A column whose type the plan leaves open
          takes the type of its rows, so its schema can differ between
          inputs: rows of several types raise ``"missing_capability"``, a
          zero-row result takes the type the scanned geometry holds or
          raises ``"missing_capability"`` when that geometry mixes types, and
          a result of only NULL rows is Polygon. A NULL constant of an open type
          raises ``"missing_capability"``.
        - ``"wkb"``: ISO WKB for a column whose CRS GeoArrow names, EWKB
          otherwise.
        - ``"ewkb"``: EWKB.

        Any other value raises ValueError.

        ``"geoarrow"`` promotes LineString rows of a MultiLineString column
        and Polygon rows of a MultiPolygon column to one-part Multi
        geometries. Native GeoArrow writes the EMPTY members of a Multi
        geometry it holds, an EMPTY MultiPoint member as NaN ordinates and any
        other as an empty list; which members a geometry read from a file holds
        is stated in ``backends/cudf/contracts/geometry-results.md``.
        ``Result.rows`` gives a GeoArrow geometry as ISO WKB.
        """
        if not isinstance(text, str):
            raise TypeError("SQL must be text")
        if not text.strip() or "\x00" in text:
            raise ValueError("SQL must be nonempty text without NUL")
        sources, prepared, registered = _sources_json(tables)
        return Result(self._native.execute(text, sources, prepared, registered,
                                          geometry_encoding))

    def sql_chunked(self, text: str, *, tables: Mapping, chunk_read_limit: int = 0,
                    geometry_encoding: str = "auto") -> ChunkedResultReader:
        """``sql`` whose result is read in chunks through a
        ChunkedResultReader.

        ``chunk_read_limit`` bounds each chunk's GPU bytes, with at least one
        row per chunk; 0 lets the plan choose the chunks. A query whose plan
        does not stream its result, or one with an input cuGeo reads in
        chunks or in partitions to fit GPU memory, returns the whole result
        as one chunk (``streamed`` is false), which must fit in GPU memory.
        The first chunk is computed before this returns, so a failure the
        query recovers from (a retry with a smaller working set, say) is
        recovered here; a failure it does not raises QueryError as ``sql``
        does.

        ``geometry_encoding`` is as in ``sql``, except that every chunk has
        the reader's schema: under ``"auto"`` a column the plan proves
        LineString or MultiLineString (Polygon or MultiPolygon) is
        ``geoarrow.wkb`` (ISO WKB) in every chunk of a streamed result,
        where ``sql`` decides between the Multi type and ``geoarrow.wkb``
        from the result's rows. Under ``"geoarrow"`` a column whose type the
        plan leaves to the rows makes the query run whole, as one chunk. A
        column whose SRID its rows decide (one-argument ``ST_GeomFromWKB``)
        has the SRID of the result's non-NULL geometries, 0 when there are
        none: the reader's schema waits for the first chunk with one, and
        chunks before it holding only NULL geometries follow the schema.
        Chunks computed while it waits count against the session's GPU
        memory as chunks the caller holds do.
        """
        if not isinstance(text, str):
            raise TypeError("SQL must be text")
        if not text.strip() or "\x00" in text:
            raise ValueError("SQL must be nonempty text without NUL")
        _check_chunk_read_limit(chunk_read_limit)
        sources, prepared, registered = _sources_json(tables)
        return ChunkedResultReader(self._native.execute_chunked(
            text, sources, prepared, registered, geometry_encoding, chunk_read_limit))

    def prepare_geometry(self, table, *, geometry) -> PreparedGeometry:
        """Prepare geometry column ``geometry`` of the Parquet file or
        dataset ``table`` describes, for this session's queries.

        Opens the session's native context, as a first query does, and
        reads nothing: the first query that reads the column whole decodes
        it for the object. A column the file does not have is never decoded
        for the object, and queries read the Table as without it. A Table of
        another reader, or with reader options, raises QueryError with
        ``refusal_class`` ``"missing_capability"`` and ``stage``
        ``"source_binding"``; a path that names no reader raises it with no
        refusal class. A closed session raises ValueError.
        """
        if not isinstance(table, Table):
            raise TypeError("prepare_geometry needs a cugeo.geometry.Table")
        if not isinstance(geometry, str):
            raise TypeError("geometry must be a column name")
        if not geometry or "\x00" in geometry:
            raise ValueError("geometry must be a nonempty column name without NUL")
        native = self._native.prepare_geometry(
            json.dumps(_source_json(table), allow_nan=False), geometry)
        return PreparedGeometry(native, table, geometry, self.device)

    def table_from_cudf(self, frame, *, copy, producer_stream=None) -> RegisteredTable:
        """Register actual cuDF attributes on this session's device.

        ``copy`` must be Boolean: true snapshots before return; false retains
        immutable producer buffers through the final consumer, including a
        deferred root. Native normalization copies use this session's budget
        and count in owned_device_bytes; producer conversions allocate on the
        producer's current resource.
        Labels must be unique text. Promote semantic index values into ordinary
        columns explicitly. Text named geometry stays text; no CRS is inferred.

        An explicit live integer stream or version 0 __cuda_stream__ object
        orders prior writes before cuDF export, in the selected current CUDA
        context. The Python stream object is retained. None uses ordinary cuDF
        default-stream semantics. Later concurrent writes are the caller's
        responsibility. Native errors preserve their status and refusal class.
        """
        from ._cudf import register

        return register(self, frame, copy=copy, producer_stream=producer_stream)

    def table_from_arrow(self, obj, *, geometry=None, copy=False) -> RegisteredTable:
        """Register ``obj`` as a source held on this session's device.

        ``obj`` is a Result of this session or an Arrow producer of a struct
        (record batch) schema, read through the first of
        ``__arrow_c_device_array__``, ``__arrow_c_device_stream__``,
        ``__arrow_c_array__`` and ``__arrow_c_stream__`` it has. Host
        batches are uploaded. A stream is read once, here, one batch at a
        time: each batch is copied to the GPU and released before the next
        is pulled, so the producer need not hold the whole stream; the stream
        is released before this returns. A single CUDA batch is borrowed
        unless ``copy`` is true, and must not be written while the table is
        alive; to find one in a stream without ``copy``, the first CUDA batch
        is held until the second is pulled. Every other input is copied
        into memory the table owns. A batch's ``sync_event`` is waited on
        before it is read. A Result source keeps the Result's GPU memory and
        gets a new row domain; ``copy`` has no effect on it.

        Columns keep their values in cuGeo's types: booleans, 32- and 64-bit
        integers, doubles, dates, text, binary, decimals of precision 1 to
        38 with a scale from 0 to their precision (DECIMAL64 up to
        precision 18, DECIMAL128 above; a present value outside 64 or 128
        bits, as stored, raises QueryError here), timestamps and durations
        in milliseconds or microseconds (seconds and nanoseconds are
        converted). Other columns
        register, and a query that reads one raises QueryError
        (``refusal_class`` ``"missing_capability"``).

        A planar XY native GeoArrow column whose CRS is unknown or names
        a catalog SRID is a Geometry source. A CRS names an SRID when it
        is a fixed ``crs_type: "srid"`` CRS or a CRS object, such as
        PROJJSON, carrying an SRID's identifier
        (``{"id": {"authority": "EPSG", "code": 4326}}``). Select it
        directly, as in ``SELECT g FROM t``. Its fixed SRID is retained
        in result GeoArrow metadata as canonical decimal text. Coordinates
        are unchanged. An omitted or null ``crs`` remains unspecified in
        external metadata, while the decoded SQL geometry has SRID 0.
        Both ``"auto"`` and ``"geoarrow"`` publish native GeoArrow.
        One-argument ``ST_GeomFromWKB(g)`` over a Geometry source preserves
        its SRID, family, NULL/EMPTY values and row domain.

        A ``geoarrow.wkb`` column whose CRS is unknown or names a catalog
        SRID is a Geometry source of every family with that SRID. A row the
        WKB decoder refuses, such as a GeometryCollection, raises QueryError
        when a query reads it; publishing the column with Z or M rows raises
        QueryError with ``refusal_class`` ``"missing_capability"``.

        Binary columns named in ``geometry``, and binary columns with only
        the EWKB metadata of a Result's Arrow export, stay Binary.
        ``geometry`` is a column name (WKB) or a mapping of names
        to ``"wkb"`` or ``"ewkb"``. Decode these with one-argument
        ``ST_GeomFromWKB``. Binary decode starts with Unknown CRS; each
        record's EWKB SRID decides its label, or zero without one, regardless
        of source metadata. Native layouts outside planar XY, and native or
        ``geoarrow.wkb`` columns whose CRS metadata names no catalog SRID,
        such as ``{"crs": "EPSG:4326"}`` without ``crs_type: "srid"``, also
        use that binary source path.
        An EWKB row whose SRID conflicts with the column's declared EPSG
        CRS raises QueryError (``SRID_MISMATCH``).
        A Result's geometry columns register in its published encoding
        and retain the CRS its GeoArrow metadata names: native GeoArrow and
        ``geoarrow.wkb`` columns are Geometry, EWKB columns Binary. A Result published with
        ``"geoarrow"`` holds LineString and Polygon rows of a Multi column
        promoted to one-part Multi geometries, so a query over the
        registered Result can answer ``ST_GeometryType`` or
        ``GeometryType`` differently than the same expressions in one
        query; ``"auto"``, ``"wkb"`` and ``"ewkb"`` keep each row's type.

        Raises QueryError with ``refusal_class`` ``"missing_capability"`` for
        ``list_view``, ``large_list_view``, dictionaries, managed memory,
        devices other than CPU and CUDA, and edges other than planar, before
        any buffer is read;
        with ``"resource_limit"`` when the table does not fit the session's
        GPU memory or holds more than 2**31 - 1 rows; and with
        no refusal class for invalid input: a batch on another device
        (``DEVICE_MISMATCH``) or CUDA context, mismatched batches, or a
        failing producer stream.
        """
        if not isinstance(copy, bool):
            raise TypeError("copy must be a bool")
        declarations = _geometry_declarations(geometry)
        if isinstance(obj, Result):
            if declarations:
                raise ValueError("a Result's geometry columns are already typed; "
                                 "geometry applies to Arrow producers")
            return RegisteredTable(self._native.register_result(obj._native()))
        if hasattr(obj, "__arrow_c_device_array__"):
            schema, array = obj.__arrow_c_device_array__()
            native = self._native.register_device_array(schema, array, declarations, copy)
        elif hasattr(obj, "__arrow_c_device_stream__"):
            native = self._native.register_device_stream(
                obj.__arrow_c_device_stream__(), declarations, copy)
        elif hasattr(obj, "__arrow_c_array__"):
            schema, array = obj.__arrow_c_array__()
            native = self._native.register_array(schema, array, declarations, copy)
        elif hasattr(obj, "__arrow_c_stream__"):
            native = self._native.register_stream(obj.__arrow_c_stream__(), declarations, copy)
        else:
            raise TypeError("table_from_arrow needs a cugeo.geometry.Result or an object with "
                            "an Arrow PyCapsule producer method")
        return RegisteredTable(native)


def set_device_reserve_policy(policy: str) -> None:
    """Choose, for the whole process, what cuGeo's device pool does with the
    GPU memory free in its reserve once the process is idle: ``"release"``,
    the default, keeps it while the process runs queries, so queries that
    follow one another within one second reuse it, and returns it to the
    device once the process has run no query in a session without a
    ``memory_resource`` for one second, and when a
    session's native context is destroyed. Only the free reserve goes back:
    tables, results and other live memory stay. Memory freed after that
    return, such as a result released later, stays in the reserve until the
    process next idles after a query or a session's native context is
    destroyed. ``"retain"`` keeps it for
    later queries of every session, also across longer pauses, saving the
    time to map it again, and the CUDA driver returns it at process exit.
    Only an application that owns its process, such as a script or service
    that pauses between queries, chooses ``"retain"``; a library that embeds
    cuGeo leaves the policy alone.

    The choice applies from the next idle return or end of a session's native
    context, in sessions already open too. A retained reserve still counts as
    free GPU memory for each query's budget and ``device_memory_limit``, and is
    returned to the device whenever a query needs the memory.
    Sessions with a ``memory_resource`` use no cuGeo pool and are unaffected.
    The native library is the one ``cugeo.geometry.sql`` loads, checked in the
    same way; CUDA is not initialized. Any other string raises ``ValueError``
    and a non-string ``TypeError``, before the library loads. A missing or
    unloadable library or a digest-pin mismatch raises
    ``cugeo.geometry.QueryError`` with no ``layer``. When the native
    library refuses the policy, the ``QueryError`` has ``layer`` ``"native"``
    and the refusal's ``native_status``: ``NATIVE_STATUS["NOT_OPERATIONAL"]``
    from a library built without CUDA, and
    ``NATIVE_STATUS["CONTEXT_MISMATCH"]`` in a process forked after the
    library loaded.
    """
    _rust.set_device_reserve_policy(policy)


_default_sessions = {}
_default_lock = threading.Lock()


def _default(device):
    with _default_lock:
        session = _default_sessions.get(device)
        if session is None:
            session = _default_sessions[device] = Session(device)
        return session


def prepare_geometry(table, *, geometry, device: int = 0) -> PreparedGeometry:
    """Prepare ``table``'s geometry column ``geometry`` in the default
    session of ``device``, created by the first call for that device;
    ``sql`` on that device reads it. See Session.prepare_geometry."""
    if isinstance(device, bool) or not isinstance(device, int):
        raise TypeError("device must be an int CUDA device ordinal")
    if device < 0:
        raise ValueError("device must be a CUDA device ordinal")
    return _default(device).prepare_geometry(table, geometry=geometry)


def table_from_cudf(frame, *, copy, producer_stream=None, device: int = 0) -> RegisteredTable:
    """Register cuDF attributes in the default session of device.

    See Session.table_from_cudf for copy, index, stream and lifetime rules.
    """
    if isinstance(device, bool) or not isinstance(device, int):
        raise TypeError("device must be an int CUDA device ordinal")
    if device < 0:
        raise ValueError("device must be a CUDA device ordinal")
    if type(copy) is not bool:
        raise TypeError("copy must be a bool")
    return _default(device).table_from_cudf(frame, copy=copy, producer_stream=producer_stream)


def table_from_arrow(obj, *, geometry=None, copy=False, device: int = 0) -> RegisteredTable:
    """Register ``obj`` in the default session of ``device``, created by the
    first call for that device; ``sql`` on that device reads it. See
    Session.table_from_arrow."""
    if isinstance(device, bool) or not isinstance(device, int):
        raise TypeError("device must be an int CUDA device ordinal")
    if device < 0:
        raise ValueError("device must be a CUDA device ordinal")
    return _default(device).table_from_arrow(obj, geometry=geometry, copy=copy)


def sql(text: str, *, tables: Mapping, device: int = 0,
        geometry_encoding: str = "auto") -> Result:
    """Execute SQL on the default session of ``device``, created by the
    first call for that device.

    See Session.sql, which ``geometry_encoding`` is passed to. A default
    session sets no device memory limit (on an integrated device its context
    still has the bound Session describes) and uses the process bootstrap
    read when it is created.
    """
    if not isinstance(text, str):
        raise TypeError("SQL must be text")
    if not text.strip() or "\x00" in text:
        raise ValueError("SQL must be nonempty text without NUL")
    if isinstance(device, bool) or not isinstance(device, int):
        raise TypeError("device must be an int CUDA device ordinal")
    if device < 0:
        raise ValueError("device must be a CUDA device ordinal")
    _sources_json(tables)
    return _default(device).sql(text, tables=tables, geometry_encoding=geometry_encoding)


def sql_chunked(text: str, *, tables: Mapping, device: int = 0, chunk_read_limit: int = 0,
                geometry_encoding: str = "auto") -> ChunkedResultReader:
    """``sql_chunked`` on the default session of ``device``, created by the
    first call for that device. See Session.sql_chunked."""
    if not isinstance(text, str):
        raise TypeError("SQL must be text")
    if not text.strip() or "\x00" in text:
        raise ValueError("SQL must be nonempty text without NUL")
    if isinstance(device, bool) or not isinstance(device, int):
        raise TypeError("device must be an int CUDA device ordinal")
    if device < 0:
        raise ValueError("device must be a CUDA device ordinal")
    _check_chunk_read_limit(chunk_read_limit)
    _sources_json(tables)
    return _default(device).sql_chunked(text, tables=tables, chunk_read_limit=chunk_read_limit,
                                        geometry_encoding=geometry_encoding)
