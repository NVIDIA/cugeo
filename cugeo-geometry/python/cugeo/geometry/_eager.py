# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eager wrappers over immutable geometry and public cuDF attributes and indexes."""

_NO_DEFAULT = object()


def _require_eager_dependencies():
    from importlib import import_module

    try:
        for name in ('pyarrow', 'pandas', 'cudf'):
            import_module(name)
    except ImportError as error:
        raise ImportError(
            'Geometry eager calls require the supported source installation with the repaired '
            'pylibcudf producer. From cugeo-geometry/ in a checkout, run '
            '`uv sync --locked --no-default-groups --group cudf --extra geopandas`; '
            'see docs/site/guide/how-to/install-geometry-for-the-interface-you-use.md#install-and-check-your-interface'
        ) from error


def _with_pandas_index(table, index):
    import json
    import pandas as pd
    import pyarrow as pa

    empty = table.schema.empty_table().to_pandas(ignore_metadata=True)
    payload = pa.Table.from_pandas(empty, schema=table.schema.remove_metadata(), preserve_index=False)
    indexed = pa.Table.from_pandas(pd.DataFrame(index=index), preserve_index=None)
    metadata = json.loads(payload.schema.metadata[b"pandas"])
    index_metadata = json.loads(indexed.schema.metadata[b"pandas"])
    index_columns = index_metadata["index_columns"]
    for i, field in enumerate(indexed.schema):
        name = field.name
        suffix = 0
        while name in table.column_names:
            name = f"__index_level_{suffix}__"
            suffix += 1
        table = table.append_column(field.with_name(name), indexed.column(i))
        index_columns[i] = name
        index_metadata["columns"][i]["field_name"] = name
    metadata["index_columns"] = index_columns
    metadata["columns"].extend(index_metadata["columns"])
    return table.replace_schema_metadata({**(table.schema.metadata or {}), b"pandas": json.dumps(metadata).encode()})


def _row_options(axis, inplace, *, series=False):
    from pandas.api.types import is_bool

    if inplace is not None and not is_bool(inplace):
        raise ValueError('inplace must be a bool')
    if isinstance(axis, (list, tuple)):
        raise TypeError('supplying multiple axes is not supported')
    if axis not in (0, 'index', 'rows'):
        if not series and axis in (1, 'columns'):
            return True
        raise ValueError(f'No axis named {axis}')
    return False


def _profile(detail):
    from . import _missing_capability

    error = _missing_capability(detail)
    error.stage = "input_load"
    return error


def _occurrence_alignment(left, right, align, operation='Intersects'):
    import warnings
    import cudf
    import numpy as np

    mixed = {left.dtype.kind, right.dtype.kind} == {'i', 'u'}
    equal = False
    if align is None or align:
        if mixed and len(right) and (len(left) or left.dtype.kind == 'u'):
            import cupy as cp

            unsigned, signed = (left, right) if left.dtype.kind == 'u' else (right, left)
            u, i = unsigned.to_cupy(), signed.to_cupy()
            nonnegative, signed_fit, unsigned_fit, equal = cp.stack((
                cp.all(i >= 0), cp.all(i <= np.iinfo(unsigned.dtype).max), cp.all(u <= 2**63 - 1),
                cp.all(i >= 0) & cp.all(u == i.astype('uint64')) if len(u) == len(i) else cp.asarray(False))).get()
        else:
            equal = not len(left) and not len(right) or left.equals(right)
    if align is None:
        align = True
        if not equal:
            warnings.warn(
                "The indices of the left and right GeoSeries' are not equal, and therefore they will be aligned "
                "(reordering and/or introducing missing values) before executing the operation. "
                "If this alignment is the desired behaviour, you can silence this warning by passing 'align=True'. "
                "If you don't want alignment and protect yourself of accidentally aligning, you can pass 'align=False'.",
                UserWarning, stacklevel=4)
    if not align:
        if len(left) != len(right):
            raise ValueError(f'Lengths of inputs do not match. Left: {len(left)}, Right: {len(right)}')
        return left, None, None
    if equal:
        return left, None, None
    import cupy as cp

    original = left
    name = left.name if len(left) else right.name
    range_result = isinstance(left, cudf.RangeIndex) or (not len(left) and isinstance(right, cudf.RangeIndex))
    object_common = False
    if not len(left):
        dtype = left.dtype if mixed and left.dtype.kind == 'u' and nonnegative and signed_fit else right.dtype
        left, right = left.astype(dtype), right.astype(dtype)
    elif not len(right):
        right = right.astype(left.dtype)
    elif left.dtype.kind != right.dtype.kind and {left.dtype.kind, right.dtype.kind} - {'i', 'u'}:
        raise _profile(f'{operation} alignment requires homogeneous integer or string keys')
    elif mixed:
        if left.dtype.kind == 'u' and nonnegative and signed_fit:
            dtype = left.dtype
        else:
            dtype = np.promote_types(left.dtype, right.dtype)
            object_common = unsigned.dtype.itemsize == 8
            if object_common:
                if unsigned_fit:
                    dtype = 'int64'
                elif nonnegative:
                    dtype = 'uint64'
                else:
                    raise _profile('aligned integer labels require an object index unavailable in public cuDF')
        left, right = left.astype(dtype), right.astype(dtype)
    a = cudf.Series(cudf.RangeIndex(len(left)), dtype='int64')
    b = cudf.Series(cudf.RangeIndex(len(right)), dtype='int64')
    # Struct children retain nullable integer ordinals through public cuDF outer merge.
    x = cudf.DataFrame({'key': cudf.Series(left), 'a': a.to_frame(name='position').to_struct()})
    y = cudf.DataFrame({'key': cudf.Series(right), 'b': b.to_frame(name='position').to_struct()})
    paired = x.merge(y, on='key', how='outer')
    paired['a'] = paired['a'].struct.field(0)
    paired['b'] = paired['b'].struct.field(0)
    paired = paired.sort_values(['key', 'a', 'b']).reset_index(drop=True)
    if object_common:
        l, r = left.to_cupy(), right.to_cupy()
        ordered, unique, same_left, same_right = cp.stack((
            cp.all(l[1:] >= l[:-1]) & cp.all(r[1:] >= r[:-1]),
            cp.all(l[1:] > l[:-1]) | cp.all(r[1:] > r[:-1]),
            cp.all(paired['a'].fillna(-1).to_cupy() == cp.arange(len(paired))) if len(paired) == len(left) else cp.asarray(False),
            cp.all(paired['b'].fillna(-1).to_cupy() == cp.arange(len(paired))) if len(paired) == len(right) else cp.asarray(False))).get()
        if not ordered or not unique or (same_right and not same_left):
            raise _profile('aligned integer labels require an object index unavailable in public cuDF')
        if same_left:
            return original, paired['a'], paired['b']
    if (not range_result and isinstance(right, cudf.RangeIndex) and right.step > 0
            and not object_common and left.dtype.kind == 'i'
            and len(paired) == len(right) and paired['b'].null_count == 0 and left.is_monotonic_increasing):
        index = right if [original.name] == [right.name] else right.rename(name)
        return index, paired['a'], paired['b']
    if (not range_result and isinstance(right, cudf.RangeIndex)
            and (right.step > 0 or (len(right) == 1 and original.dtype.itemsize < 8))
            and not object_common and left.dtype.kind == 'i'
            and len(paired) == len(original) and left.is_monotonic_increasing):
        return original, paired['a'], paired['b']
    index = cudf.Index(paired['key'], name=name)
    if range_result and not object_common and index.dtype == np.dtype('int64'):
        values, keys = index.to_cupy(), right.to_cupy()
        first, last, uniform, right_range = cp.stack((
            values[0], values[-1], cp.all(cp.diff(values)[1:] == cp.diff(values)[:1]),
            cp.all(cp.diff(keys)[1:] == cp.diff(keys)[:1]) & (cp.all(cp.diff(keys) > 0)))).get()
        if len(left) and len(right) and original.step > 0 and right_range:
            name = left.name if left.name == right.name else None
        if uniform:
            step = (int(last) - int(first)) // (len(index) - 1) if len(index) > 1 else 1
            if step:
                index = cudf.RangeIndex(int(first), int(last) + step, step, name=name)
        index.name = name
    return index, paired['a'], paired['b']


def _distance_argument(distance, *, buffer=False):
    """Normalize numeric scalars; retain arrays under the caller's admission policy."""
    import numpy as np

    if not buffer:
        dtype = getattr(distance, 'dtype', None)
        if dtype is not None and not isinstance(dtype, np.dtype):
            import pandas as pd

            if isinstance(distance, pd.arrays.NumpyExtensionArray):
                dtype = getattr(dtype, 'numpy_dtype', dtype)
            elif isinstance(dtype, pd.ArrowDtype):
                dtype = None
        if dtype is not None and not np.can_cast(dtype, np.float64, casting='safe'):
            raise TypeError("distance elements must be real numbers")
    if isinstance(distance, np.ndarray) and distance.ndim == 0:
        distance = distance.item()
    if isinstance(distance, (bool, int, float, np.bool_, np.integer, np.floating)):
        return float(distance)
    import cudf

    if buffer:
        import pandas as pd

        if isinstance(distance, (list, tuple, np.ndarray, pd.Series, cudf.Series)):
            return distance
        raise TypeError("distance must be a real scalar")
    array = distance if isinstance(distance, cudf.Series) else np.asarray(distance)
    if not np.can_cast(array.dtype, np.float64, casting='safe'):
        raise TypeError("distance elements must be real numbers")
    if array.ndim != 1:
        raise ValueError("distance must be one-dimensional")
    return array


def _buffer_options(resolution, cap_style, join_style, mitre_limit, single_sided):
    """Validate scalar Buffer options; return resolution and valid capability gaps."""
    import math
    import numpy as np

    styles = []
    for name, value, choices in (("cap_style", cap_style, ("round", "flat", "square")),
                                 ("join_style", join_style, ("round", "mitre", "bevel"))):
        if isinstance(value, str):
            if value not in choices:
                raise ValueError(f"unknown {name}")
            value = choices.index(value) + 1
        styles.append(value)
    for name, value in (("resolution", resolution), ("cap_style", styles[0]),
                        ("join_style", styles[1]), ("mitre_limit", mitre_limit),
                        ("single_sided", single_sided)):
        if not np.isscalar(value):
            raise TypeError(f"{name} must be scalar")
    quadrant_segments = int(resolution)
    styles = [int(value) for value in styles]
    if any(value < 0 or value > 3 for value in styles):
        raise ValueError("unknown buffer style")
    if not isinstance(mitre_limit, (bool, int, float, np.bool_, np.integer, np.floating)):
        raise TypeError("mitre_limit must be a real scalar")
    gaps = []
    if not -(2**31) <= quadrant_segments < 2**31:
        if isinstance(resolution, np.integer):
            gaps.append("resolution outside Int32")
        else:
            raise OverflowError("resolution is outside Int32")
    elif quadrant_segments > 65536:
        gaps.append("resolution above 65536")
    if not isinstance(resolution, (int, np.integer, np.bool_)):
        gaps.append("noninteger resolution")
    if styles != [1, 1]:
        gaps.append("cap/join style")
    if bool(single_sided):
        gaps.append("single_sided")
    if not math.isfinite(float(mitre_limit)):
        gaps.append("nonfinite mitre_limit")
    return max(1, quadrant_segments), gaps


def _contains_binary(dtype):
    import pyarrow as pa

    if isinstance(dtype, pa.BaseExtensionType):
        return _contains_binary(dtype.storage_type)
    if (pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype)
            or pa.types.is_fixed_size_binary(dtype) or pa.types.is_binary_view(dtype)):
        return True
    if pa.types.is_dictionary(dtype):
        return _contains_binary(dtype.value_type)
    return any(_contains_binary(dtype.field(i).type) for i in range(dtype.num_fields))


def _reject_host_selector(key, index):
    import numpy as np
    import pandas as pd

    if isinstance(key, slice):
        if key.step == 0:
            raise ValueError("slice step cannot be zero")
        raise _profile("eager row slices are outside the selector profile")
    if (isinstance(key, list) and key and all(isinstance(value, (bool, np.bool_)) for value in key)
            or isinstance(key, np.ndarray) and key.dtype.kind == "b"):
        if len(key) != len(index):
            raise ValueError("Boolean selector length must match the frame")
        raise _profile("host Boolean selectors are outside the eager profile")
    if isinstance(key, pd.Series) and key.dtype.kind == "b":
        if not index.isin(key.index).all():
            raise ValueError("mask index lacks frame labels")
        raise _profile("host Boolean Series are outside the eager profile")


def _arrow_index(table, geometries, *, restore):
    import pyarrow as pa
    from pandas.api.types import is_integer_dtype, is_string_dtype

    try:
        metadata = table.schema.pandas_metadata
        if not isinstance(metadata, dict):
            return None, []
        descriptors = metadata.get("index_columns")
        if not isinstance(descriptors, list) or len(descriptors) != 1:
            return None, []
        descriptor = descriptors[0]
        fields = []
        if isinstance(descriptor, str):
            if descriptor not in table.column_names or descriptor in geometries:
                return None, []
            dtype = table.schema.field(descriptor).type
            if not (pa.types.is_integer(dtype) or pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
                return None, []
            if table[descriptor].null_count:
                return None, []
            fields = [descriptor]
        elif not isinstance(descriptor, dict) or descriptor.get("kind") != "range":
            return None, []
        selected = table if restore else table.slice(0, 0)
        index = selected.select(fields).to_pandas().index
        if (index.nlevels != 1 or len(index) != len(selected) or index.hasnans
                or not (is_integer_dtype(index.dtype) or is_string_dtype(index.dtype))):
            return None, []
        return index, fields
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, pa.ArrowException):
        return None, []


def _geometry_schema(source):
    import pyarrow as pa
    from ._geopandas import _geometry_fields, _layout, geometry_field

    metadata = source._native.geometry_metadata()
    types = [field["value_type"] for field in metadata]
    _geometry_fields(types)
    schema = pa.schema([pa.Field._import_from_c_capsule(source._native.geometry_schema(i))
                        for i in range(len(metadata))])
    schema = pa.schema([geometry_field(field, value) for field, value in zip(schema, types)])
    for field, value in zip(schema, types):
        _layout(field, value["data"]["detail"], pa)
    return schema


class GeoDataFrame:
    """Retained planar XY geometry and public cuDF rows.

    Construct with from_arrow. Index labels identify occurrences only in order;
    native geometry is selected by positional maps. Mutable cuDF exports copy.
    """
    __slots__ = ("_attributes", "_values", "_columns", "_active", "_session", "_schema")

    def __init__(self):
        raise TypeError("use GeoDataFrame.from_arrow")

    @classmethod
    def from_arrow(cls, obj, *, geometry, active_geometry=None, index=None, session=None):
        """Snapshot Arrow input with explicit WKB/EWKB or native GeoArrow geometry.

        The first declared geometry is active by default. A matching public cuDF
        integer/string index overrides supported single-level pandas Arrow index
        metadata; with neither, use a RangeIndex. Duplicate labels keep occurrence
        order. Admitted physical index fields are excluded from columns.
        A Session supplies native ownership; omitted uses the default.
        """
        _require_eager_dependencies()
        import cudf
        import pyarrow as pa
        from . import LazyFrame, RegisteredTable, Result, Session, _CUDF_UNREPRESENTED, _default, _geometry_declarations

        if session is not None and not isinstance(session, Session):
            raise TypeError("session must be a Session or None")
        session = _default(0) if session is None else session
        if session.closed:
            raise ValueError("the session is closed")
        declarations = _geometry_declarations(geometry)
        retained = session.table_from_arrow(obj, geometry=geometry, copy=True) if isinstance(obj, Result) else None
        table = None if retained is not None else pa.table(obj)
        source_schema = (pa.Schema._import_from_c_capsule(obj.__arrow_c_schema__())
                         if retained is not None else table.schema)
        row_count = len(obj) if retained is not None else len(table)
        columns = tuple(source_schema.names)
        if any(not isinstance(name, str) for name in columns):
            raise _profile("eager column labels must be text")
        if len(set(columns)) != len(columns):
            raise _profile("eager column labels must be unique")
        declared = [name for name, _ in declarations]
        for field in source_schema:
            extension = (field.metadata or {}).get(b"ARROW:extension:name", b"")
            if extension.startswith(b"geoarrow.") or b"spatial-cudf.geometry-encoding" in (field.metadata or {}):
                if field.name not in declared:
                    declared.append(field.name)
        if not declared:
            raise ValueError("declare at least one geometry column")
        if any(name not in columns for name in declared):
            raise ValueError("geometry column is absent")
        if active_geometry is not None and not isinstance(active_geometry, str):
            raise TypeError("active_geometry must be text or None")
        active = declared[0] if active_geometry is None else active_geometry
        if active not in declared:
            raise ValueError("active_geometry must select a declared geometry column")
        if index is not None:
            from cudf.api.types import is_integer_dtype, is_string_dtype

            if not isinstance(index, cudf.Index):
                raise TypeError("index must be a public cuDF Index")
            if len(index) != row_count:
                raise ValueError("index length must match the Arrow rows")
            if isinstance(index, cudf.MultiIndex):
                raise _profile("eager index requires one level")
            if not (is_integer_dtype(index.dtype) or is_string_dtype(index.dtype)):
                raise _profile("eager index labels must be homogeneous integers or strings")
            if index.hasnans:
                raise _profile("missing index labels are outside the eager profile")
        if table is not None:
            restored_index, index_fields = _arrow_index(table, declared, restore=index is None)
            columns = tuple(name for name in columns if name not in index_fields)
            if index is None and restored_index is not None:
                index = cudf.from_pandas(restored_index)
        if retained is None:
            retained = session.table_from_arrow(table.select(declared), geometry=geometry, copy=True)
        registered_names = columns if table is None else declared
        from . import QueryError
        try:
            values = RegisteredTable(session._native.geometry_source(
                retained._native, [registered_names.index(name) for name in declared]))
            geometry_schema = _geometry_schema(values)
        except QueryError as error:
            error.stage = "input_load"
            raise
        names = [name for name in columns if name not in declared]
        if any(_contains_binary(source_schema.field(name).type) for name in names):
            raise _profile("ordinary binary attributes have no public cuDF representation")
        if table is not None:
            attributes = cudf.DataFrame.from_arrow(table.select(names).replace_schema_metadata(None))
        else:
            qualified = [name for name, metadata in zip(columns, obj.type_metadata)
                         if name in names and metadata["data"]["kind"] not in _CUDF_UNREPRESENTED]
            fallback = [name for name in names if name not in qualified]
            attributes = (LazyFrame(retained).select(qualified).collect(session=session).to_cudf()
                          if qualified else cudf.DataFrame(index=cudf.RangeIndex(row_count)))
            if fallback:
                host = pa.table(obj._native().host_table([columns.index(name) for name in fallback]))
                for name in fallback:
                    attributes[name] = cudf.Series.from_arrow(host[name])
            attributes = attributes[names]
        attributes.index = cudf.RangeIndex(row_count) if index is None else index.copy(deep=True)
        fields = [geometry_schema.field(name) if name in declared else source_schema.field(name)
                  for name in columns]
        schema = pa.schema(fields, metadata={k: v for k, v in (source_schema.metadata or {}).items() if k != b"pandas"})
        return cls._from_parts(attributes, {name: (values, i) for i, name in enumerate(declared)},
                               columns, active, session, schema)

    @classmethod
    def _from_parts(cls, attributes, values, columns, active, session, schema):
        frame = object.__new__(cls)
        frame._attributes = attributes
        frame._values = {name: values[name] for name in columns if name in values}
        frame._columns, frame._active, frame._session, frame._schema = tuple(columns), active, session, schema
        return frame

    @property
    def _geometry_names(self):
        return tuple(self._values)

    def _metadata(self, name):
        source, ordinal = self._values[name]
        return source._native.geometry_metadata()[ordinal]

    def _column(self, name):
        source, ordinal = self._values[name]
        return source, source._native.geometry_metadata()[ordinal]["name"]

    def __len__(self):
        return len(self._attributes)

    @property
    def columns(self):
        """Independent column-label metadata in declared order."""
        import pandas as pd
        return pd.Index(self._columns)

    @property
    def index(self):
        """An independent snapshot of the occurrence index."""
        return self._attributes.index.copy(deep=True)

    @property
    def active_geometry_name(self):
        return self._active

    @property
    def crs(self):
        return None if self._active is None else self._column_crs(self._active)

    def _column_crs(self, name):
        from ._geopandas import _crs
        value = self._metadata(name)["value_type"]
        return _crs(value["data"]["detail"])

    @property
    def schema(self):
        return self._schema

    @property
    def geometry(self):
        if self._active is None:
            raise AttributeError("the frame has no active geometry")
        return GeoSeries._from_frame(self, self._active)

    def set_geometry(self, label):
        """Select a declared geometry in a new frame without reading rows."""
        if not isinstance(label, str):
            raise TypeError("geometry label must be text")
        if label not in self._columns or label not in self._geometry_names:
            raise ValueError("select a declared geometry column")
        return self._from_parts(self._attributes, self._values, self._columns, label,
                                self._session, self._schema)

    def set_crs(self, crs=None, epsg=None, inplace=False, allow_override=False):
        """Relabel active geometry without transforming coordinates; see GeoSeries.set_crs."""
        name = self.geometry._name
        result = self._set_crs(name, crs, epsg, allow_override)
        if inplace:
            self._values, self._schema = result._values, result._schema
            return self
        return result

    def _set_crs(self, name, crs, epsg, allow_override):
        import json
        from numbers import Integral
        from cugeo.proj import CRS
        from . import RegisteredTable, Result, _rust

        selected = crs if crs is not None else epsg
        if isinstance(selected, Integral) and not isinstance(selected, bool):
            selected = int(selected)
        target = (None if selected is None else CRS.from_user_input(selected)
                  if crs is not None else CRS.from_epsg(selected))
        current = self._column_crs(name)
        equal = current == target
        if current is not None and not equal and not allow_override:
            raise ValueError("overriding an existing CRS requires allow_override=True")
        srid = 0
        if not equal and target is not None:
            authority = target.to_authority()
            if authority is None or target != CRS.from_authority(*authority):
                raise _profile("target CRS has no executable PostGIS integer SRID")
            try:
                code = int(authority[1])
            except ValueError:
                code = 0
            srid = (_rust.geometry_srid(authority[0], code)
                    if 0 < code < 2**31 else None)
            if srid is None:
                raise _profile("target CRS has no executable PostGIS integer SRID")
        if self._session.closed:
            raise ValueError("the session is closed")
        values, schema = self._values, self._schema
        if not equal:
            source, physical = self._column(name)
            result = Result(self._session._native.geometry_set_srid(
                source._native, physical, srid,
                None if target is None else json.dumps(target.to_dict(projjson=True))))
            retained = self._session.table_from_arrow(result)
            labelled = RegisteredTable(self._session._native.geometry_source(retained._native, [0]))
            field = _geometry_schema(labelled).field(0).with_name(name)
            values = dict(values, **{name: (labelled, 0)})
            schema = schema.set(schema.get_field_index(name), field)
        return self._from_parts(self._attributes, values, self._columns, self._active,
                                self._session, schema)

    def covered_by(self, other, align=None):
        """Active-geometry CoveredBy; see GeoSeries.covered_by."""
        return self.geometry.covered_by(other, align=align)

    def touches(self, other, align=None):
        """Active-geometry Touches; see GeoSeries.touches."""
        return self.geometry.touches(other, align=align)

    def sjoin(self, df, how='inner', predicate='intersects', lsuffix='left', rsuffix='right', **kwargs):
        """Inner/left Intersects with an eager Point/polygonal frame in this live Session.

        Preserve left occurrence order, duplicate labels and bag partners; keep
        left active and all secondary geometry/CRS and admitted cuDF payload.
        Unmatched right values are missing. Stored values survive input release
        and Session close. See cugeo.geometry.sjoin for argument/refusal rules.
        """
        return sjoin(self, df, how, predicate, lsuffix, rsuffix, **kwargs)

    def sjoin_nearest(self, right, how='inner', max_distance=None, lsuffix='left', rsuffix='right',
                      distance_col=None, exclusive=False):
        """Exact native nearest occurrence pairs; see cugeo.geometry.sjoin_nearest."""
        return sjoin_nearest(self, right, how, max_distance, lsuffix, rsuffix, distance_col, exclusive)

    def disjoint(self, other, align=None):
        """Active-geometry Disjoint; see GeoSeries.disjoint."""
        return self.geometry.disjoint(other, align=align)

    @property
    def geom_type(self):
        """Active-geometry family names; see GeoSeries.geom_type."""
        return self.geometry.geom_type

    def count_coordinates(self):
        """Active-geometry stored coordinate counts; see GeoSeries.count_coordinates."""
        return self.geometry.count_coordinates()

    @property
    def total_bounds(self):
        """Active-geometry extrema; see GeoSeries.total_bounds."""
        return self.geometry.total_bounds

    @property
    def is_empty(self):
        """Active-geometry emptiness; see GeoSeries.is_empty."""
        return self.geometry.is_empty

    @property
    def centroid(self):
        """Active-geometry centroids; see GeoSeries.centroid."""
        return self.geometry.centroid

    @property
    def envelope(self):
        """Active-geometry envelopes; see GeoSeries.envelope."""
        return self.geometry.envelope

    def buffer(self, distance, resolution=16, cap_style="round", join_style="round",
               mitre_limit=5.0, single_sided=False, **kwargs):
        """Buffer the active geometry; see GeoSeries.buffer."""
        return self.geometry.buffer(distance, resolution, cap_style, join_style,
                                    mitre_limit, single_sided, **kwargs)

    def dwithin(self, other, distance, align=None):
        """Active-geometry planar DWithin; see GeoSeries.dwithin."""
        return self.geometry.dwithin(other, distance, align=align)

    def __getitem__(self, key):
        import cudf
        import pyarrow as pa

        if isinstance(key, str):
            if key not in self._columns:
                raise KeyError(key)
            return (GeoSeries._from_frame(self, key) if key in self._geometry_names
                    else self._attributes[key].copy(deep=True))
        _reject_host_selector(key, self._attributes.index)
        if isinstance(key, list):
            if any(not isinstance(name, str) for name in key):
                raise TypeError("projection labels must be text")
            for name in key:
                if name not in self._columns:
                    raise KeyError(name)
            if len(set(key)) != len(key):
                raise _profile("eager projection labels must be unique")
            geometry = [name for name in key if name in self._geometry_names]
            attributes = self._attributes[[name for name in key if name not in geometry]].copy(deep=True)
            if not geometry:
                return attributes
            return self._from_parts(attributes, self._values, key,
                                    self._active if self._active in key else None, self._session,
                                    pa.schema([self._schema.field(name) for name in key], metadata=self._schema.metadata))
        if isinstance(key, cudf.Series):
            if key.dtype.kind != "b":
                raise TypeError("a row mask must be a public cuDF Boolean Series")
            if not key.index.equals(self._attributes.index):
                if not self._attributes.index.isin(key.index).all():
                    raise ValueError("mask index lacks frame labels")
                raise _profile("eager masks require occurrence-identical indexes without alignment")
            positions = self._positions()[key.fillna(False)]
            return self._select(positions, self._attributes[key.fillna(False)].copy(deep=True))
        raise TypeError("select a text label, a list of labels or a public cuDF Boolean mask")

    def _positions(self):
        import cudf
        return cudf.Series(cudf.RangeIndex(len(self)), index=self._attributes.index, dtype="int64")

    def dropna(self, *, axis=0, how=_NO_DEFAULT, thresh=_NO_DEFAULT, subset=None,
               inplace=False, ignore_index=False):
        """Select rows by Arrow attribute NULLs and native geometry NULL state.

        EMPTY remains present. Repeated subset labels count repeatedly; how and
        thresh are exclusive. Preserve columns, geometry and index occurrences;
        ignore_index requests a RangeIndex. Requires a live Session.
        """
        import cudf
        import math
        import pyarrow as pa
        from pandas.api.types import is_list_like

        if how is not _NO_DEFAULT and thresh is not _NO_DEFAULT:
            raise TypeError('You cannot set both the how and thresh arguments at the same time.')
        column_axis = _row_options(axis, inplace)
        how = 'any' if how is _NO_DEFAULT else how
        names = list(self._columns) if subset is None else list(subset) if is_list_like(subset) else [subset]
        labels = self._attributes.index if column_axis else self._columns
        absent = [name for name in names if name not in labels] if subset is not None else []
        if absent:
            raise KeyError(absent)
        if thresh is _NO_DEFAULT and how not in ('any', 'all'):
            raise ValueError(f'invalid how option: {how}')
        if thresh is not _NO_DEFAULT and isinstance(thresh, str):
            raise TypeError('thresh must be comparable with a present-value count')
        if column_axis:
            raise _profile('eager column-axis selection requires a separate schema contract')
        if inplace:
            raise _profile('eager containers are immutable')
        geometries = list(dict.fromkeys(name for name in names if name in self._geometry_names))
        missing = None
        if geometries:
            missing = {name: self._isna(name) for name in geometries}
        columns = {}
        for position, name in enumerate(names):
            if name in geometries:
                column = missing[name].mask(missing[name], None)
            else:
                column = self._attributes[name].reset_index(drop=True)
                if pa.types.is_floating(self._schema.field(name).type):
                    column = column.astype('str')
            columns[position] = column
        keys = cudf.DataFrame(columns, index=cudf.RangeIndex(len(self)))
        if (thresh is None or thresh is not _NO_DEFAULT and (thresh != thresh or thresh > len(names))
                or not names and thresh is _NO_DEFAULT and how == 'all'):
            selected = keys.head(0)
        else:
            options = {'how': how} if thresh is _NO_DEFAULT else {'thresh': 0 if thresh <= 0 else math.ceil(thresh)}
            selected = keys.dropna(**options)
        result = self.take(selected.index)
        if ignore_index:
            result._attributes.index = cudf.RangeIndex(len(result))
        elif not len(result) and not isinstance(self.index, cudf.RangeIndex):
            result._attributes.index = self.index[:0]
        return result

    def drop_duplicates(self, subset=None, *, keep='first', inplace=False, ignore_index=False):
        """Select exact-WKB geometry and reference attribute duplicate classes.

        Keep the first, last or no repeated occurrence. Ignore index labels
        when comparing rows; retain all columns and the active geometry.
        ignore_index requests a RangeIndex. Requires a live Session.
        """
        import cudf
        import pyarrow as pa
        from pandas.api.types import is_bool, is_list_like

        if self._session.closed:
            raise ValueError('the session is closed')
        if not len(self):
            if inplace:
                raise _profile('eager containers are immutable')
            result = self.take([])
            result._attributes.index = self.index
            return result
        _row_options(0, inplace)
        if ignore_index is not None and not is_bool(ignore_index):
            raise ValueError('ignore_index must be a bool')
        names = list(self._columns) if subset is None else list(subset) if is_list_like(subset) else [subset]
        absent = set(names) - set(self._columns)
        if absent:
            raise KeyError(list(absent))
        if is_list_like(subset) and not hasattr(subset, '__len__'):
            raise TypeError('subset must be a label or a sized iterable of labels')
        if not names:
            raise ValueError('subset must select at least one column')
        if keep not in ('first', 'last', False):
            raise ValueError('keep must be either "first", "last" or False')
        if inplace:
            raise _profile('eager containers are immutable')
        geometries = list(dict.fromkeys(name for name in names if name in self._geometry_names))
        if any(pa.types.is_nested(self._schema.field(name).type) for name in names if name not in geometries):
            raise _profile('nested attribute duplicate keys are outside the eager profile')
        geometry_keys = self._geometry_keys(geometries) if geometries else None
        columns = {}
        for name in dict.fromkeys(names):
            if name in geometries:
                column = geometry_keys[name]
            else:
                field_type = self._schema.field(name).type
                column = self._attributes[name].reset_index(drop=True)
                if len(names) > 1 and pa.types.is_floating(field_type):
                    # Arrow factorization compares float bits; string validity keeps valid NaNs present.
                    missing = column.astype('str').isnull()
                    values = column.mask(missing, 0).to_cupy().view(f'int{column.dtype.itemsize * 8}')
                    column = cudf.Series(values).mask(missing)
            columns[name] = column
        keys = cudf.DataFrame(columns, index=cudf.RangeIndex(len(self)))
        selected = keys.drop_duplicates(keep=keep if keep else False)
        result = self.take(selected.index)
        if ignore_index:
            result._attributes.index = cudf.RangeIndex(len(result))
        elif not len(result) and not isinstance(self.index, cudf.RangeIndex):
            result._attributes.index = self.index[:0]
        return result

    def take(self, positions):
        """Public cuDF positional selection; reorder/repetition retain all geometry."""
        selected = self._positions().take(positions)
        attributes = self._attributes.take(positions).copy(deep=True)
        return self._select(selected, attributes)

    def _select(self, positions, attributes):
        import cudf

        index = self._attributes.index
        if isinstance(index, cudf.RangeIndex):
            count = len(positions)
            if not count:
                attributes.index = index if not len(self) else cudf.RangeIndex(0, name=index.name)
            else:
                if count == 1:
                    first, step = int(positions.iloc[0]), 1
                else:
                    import cupy as cp

                    ordered = positions.to_cupy()
                    differences = ordered[1:] - ordered[:-1]
                    first, step, uniform = cp.stack((ordered[0], differences[0],
                                                     cp.all(differences == differences[0]))).get()
                    first, step = int(first), int(step) if uniform else 0
                if step:
                    if first == 0 and step == 1 and count == len(self):
                        attributes.index = index
                    else:
                        start = index.start + first * index.step
                        stride = index.step * step
                        attributes.index = cudf.RangeIndex(start, start + count * stride, stride, name=index.name)
        return self._take(positions, attributes)

    def _take(self, positions, attributes):
        import pyarrow as pa
        from . import RegisteredTable

        table, _ = positions.astype("uint64").reset_index(drop=True).to_frame().to_pylibcudf()
        column = table.columns()[0]
        used = {}
        for source, ordinal in self._values.values():
            ordinals = used.setdefault(source, {})
            ordinals.setdefault(ordinal, len(ordinals))
        gathered = {}
        for source, ordinals in used.items():
            selected = source
            if list(ordinals) != list(range(len(source._native.geometry_metadata()))):
                selected = RegisteredTable(self._session._native.geometry_source(source._native, list(ordinals)))
            gathered[source] = RegisteredTable(self._session._native.gather_geometry(
                selected._native, selected._native, *column.__arrow_c_device_array__()))
        values = {name: (gathered[source], used[source][ordinal])
                  for name, (source, ordinal) in self._values.items()}
        fields = {name: _geometry_schema(source).field(ordinal).with_name(name)
                  for name, (source, ordinal) in values.items()}
        schema = pa.schema([fields.get(name, self._schema.field(name)) for name in self._columns],
                           metadata=self._schema.metadata)
        return self._from_parts(attributes, values, self._columns, self._active,
                                self._session, schema)

    def _isna(self, name):
        from . import Result

        source, physical = self._column(name)
        return Result(self._session._native.geometry_is_null(
            source._native, [physical])).to_cudf()[physical]

    def _measure(self, name, operation, fill_value=float("nan")):
        from . import Result

        source, physical = self._column(name)
        result = Result(operation(source._native, physical)).to_cudf()[physical]
        result = result.fillna(fill_value)
        result.index = self.index
        result.name = None
        return result

    def _bounds(self, name):
        from . import Result

        source, physical = self._column(name)
        return Result(self._session._native.geometry_bounds(source._native, physical)).to_cudf()

    def _geometry_keys(self, names):
        from . import Result

        import cudf

        keys = {}
        for name in names:
            source, ordinal = self._values[name]
            physical = self._metadata(name)["name"]
            retained = self._session._native.factorize_geometry(source._native, [ordinal])
            keys[name] = Result(self._session._native.project_geometry(retained, [physical])).to_cudf()[physical]
        return cudf.DataFrame(keys)

    def _centroid(self, name):
        from . import Result

        source, physical = self._column(name)
        result = Result(self._session._native.geometry_centroid(source._native, physical))
        frame = self.from_arrow(result, geometry=None, index=self.index, session=self._session)
        return GeoSeries._from_frame(frame, frame.active_geometry_name, result_name=None)

    def _envelope(self, name):
        from . import Result

        source, physical = self._column(name)
        result = Result(self._session._native.geometry_envelope(source._native, physical))
        frame = self.from_arrow(result, geometry=None, index=self.index, session=self._session)
        return GeoSeries._from_frame(frame, frame.active_geometry_name, result_name=None)

    def _buffer(self, name, distance, resolution):
        from . import Result

        source, physical = self._column(name)
        result = Result(self._session._native.geometry_buffer(
            source._native, physical, distance, resolution))
        frame = self.from_arrow(result, geometry=None, index=self.index, session=self._session)
        return GeoSeries._from_frame(frame, frame.active_geometry_name, result_name=None)

    def _scalar(self, name, scalar, operation, *, extended=False, missing=False, radius=_NO_DEFAULT):
        import pyarrow as pa
        import shapely
        from shapely.geometry import Point, Polygon
        from . import Result

        if not isinstance(scalar, shapely.Geometry):
            import pandas as pd

            if extended:
                import sys

                geopandas = sys.modules.get("geopandas")
                if (isinstance(scalar, GeoDataFrame) or
                        geopandas is not None and isinstance(scalar, geopandas.GeoDataFrame)):
                    scalar = scalar.geometry
            if (isinstance(scalar, GeoSeries) or
                    isinstance(scalar, pd.Series) and issubclass(scalar.dtype.type, shapely.Geometry)):
                raise _profile("geometry-Series operands are outside the eager scalar profile")
            raise TypeError("a Shapely geometry scalar is required")
        if not isinstance(scalar, (Point, Polygon)):
            raise _profile("eager scalar geometry requires Point or Polygon")
        if scalar.has_z or scalar.has_m or shapely.get_srid(scalar) != 0:
            raise _profile("scalar geometry requires XY and absent CRS/SRID zero")
        parameters = ()
        if radius is not _NO_DEFAULT:
            import math
            import warnings

            crs = self[name].crs
            if crs is not None and crs.is_geographic:
                warnings.warn("DWithin uses planar source-coordinate units for a geographic CRS.",
                              UserWarning, stacklevel=3)
            radius = _distance_argument(radius)
            if not isinstance(radius, float):
                if len(radius) not in (1, len(self)):
                    raise ValueError("distance length must match geometry occurrences")
                raise _profile("radius arrays are outside the eager scalar profile")
            if not math.isfinite(radius):
                raise _profile("nonfinite radii are outside the eager scalar profile")
            parameters = (radius,)
        owned = shapely.to_wkb(scalar)
        metadata = {key: value for key, value in (self._schema.field(name).metadata or {}).items()
                    if key in (b"ARROW:extension:metadata", b"spatial-cudf.geometry-crs-state")}
        metadata[b"ARROW:extension:name"] = b"geoarrow.wkb"
        field = pa.field("geometry", pa.large_binary(), metadata=metadata)
        literal = self._session.table_from_arrow(pa.Table.from_arrays(
            [pa.array([owned], type=field.type)], schema=pa.schema([field])), copy=True)
        source, physical = self._column(name)
        arguments = (source._native, physical, literal._native)
        if not extended:
            arguments += (False,)
        result = Result(operation(*arguments, *parameters)).to_cudf()[physical].fillna(missing)
        result.index = self.index
        result.name = None
        return result

    def _geometry_table(self):
        import pyarrow as pa

        return pa.Table.from_arrays([
            pa.Array._import_from_c_capsule(*source._native.geometry_array(ordinal))
            for source, ordinal in self._values.values()],
            schema=pa.schema([self._schema.field(name) for name in self._values]))

    def _host_attributes(self):
        import pyarrow as pa
        table = self._attributes.to_arrow(preserve_index=False)
        schema = pa.schema([self._schema.field(name) for name in self._attributes.columns])
        for i, field in enumerate(schema):
            if pa.types.is_null(field.type):
                table = table.set_column(i, field, pa.nulls(len(table)))
        return table.cast(schema)

    def to_arrow(self):
        """Explicit host Table export with standard pandas occurrence-index metadata."""
        import pyarrow as pa

        geometries = self._geometry_table()
        attributes = self._host_attributes()
        arrays = [geometries[name] if name in self._geometry_names else attributes[name]
                  for name in self._columns]
        table = pa.Table.from_arrays(arrays, schema=self._schema)
        return _with_pandas_index(table, self._attributes.index.to_pandas())

    def to_geopandas(self):
        """Explicit host GeoDataFrame export retaining every geometry and index occurrence."""
        import pandas as pd
        from ._geopandas import _consumers

        gpd, _, _ = _consumers()
        names = [name for name in self._columns if name in self._geometry_names]
        import pyarrow as pa
        from ._geopandas import convert_table

        geometry_table = self._geometry_table()
        types = [self._metadata(name)["value_type"] for name in names]
        geometries = convert_table(geometry_table, types, 0)
        attributes = self._host_attributes().to_pandas(types_mapper=pd.ArrowDtype)
        frame = gpd.GeoDataFrame(index=self._attributes.index.to_pandas())
        for name in self._columns:
            frame.insert(len(frame.columns), name,
                         geometries[name].array if name in names else attributes[name].array)
        return frame if self._active is None else frame.set_geometry(self._active)

    def __repr__(self):
        return (f"GeoDataFrame(columns={self._columns!r}, rows={len(self)}, "
                f"active_geometry={self._active!r}, crs={self.crs!r})")


class GeoSeries:
    """One retained geometry column with its occurrence index and name."""
    __slots__ = ("_frame", "_name", "_display_name")

    def __init__(self):
        raise TypeError("GeoSeries values come from a GeoDataFrame geometry column")

    @classmethod
    def _from_frame(cls, frame, name, *, result_name=_NO_DEFAULT):
        series = object.__new__(cls)
        series._frame, series._name = frame, name
        series._display_name = name if result_name is _NO_DEFAULT else result_name
        return series

    def __len__(self):
        return len(self._frame)

    @property
    def name(self):
        return self._display_name

    @property
    def index(self):
        return self._frame.index

    @property
    def crs(self):
        return self._frame._column_crs(self._name)

    @property
    def schema(self):
        return self._frame.schema.field(self._name)

    def set_crs(self, crs=None, epsg=None, inplace=False, allow_override=False):
        """Assign or clear CRS, preserving coordinates, NULL/EMPTY, index and name.

        crs takes precedence over epsg; cugeo-proj parses and compares with axis
        semantics. Unequal known CRS, including clearing, requires allow_override.
        Equivalent targets retain the original declaration/state and stored SRID.
        Unsupported native identities raise a missing-capability QueryError.
        Requires the original open Session even for zero rows and equal targets.
        Return a separate wrapper unless inplace is truthy, then return self.
        A Series rebind leaves its parent and sibling selections unchanged;
        frame mutation is visible through that frame's prior Series selections.
        Prior exports and independent containers retain immutable storage.
        Validation and native failure leave the receiver unchanged.
        """
        frame = self._frame._set_crs(self._name, crs, epsg, allow_override)
        if inplace:
            self._frame = frame
            return self
        return self._from_frame(frame, self._name, result_name=self.name)

    @property
    def geom_type(self):
        """Unnamed cuDF Series of stored families; NULL missing, EMPTY typed.

        Dtype is str with a present value, otherwise object.
        Preserve ordered index occurrences. Requires the original live Session;
        completed values survive source release and Session closure.
        """
        from . import Result

        source, physical = self._frame._column(self._name)
        result = Result(self._frame._session._native.geometry_type(
            source._native, physical)).to_cudf()[physical].str.slice(3)
        result = result.astype("object" if result.null_count == len(result) else "str")
        result.index, result.name = self.index, None
        return result

    def count_coordinates(self):
        """Unnamed cuDF int32 Series counting stored vertices, including ring closures.

        NULL and EMPTY give zero. Preserve ordered index occurrences. Requires
        the original live Session; completed values own their storage.
        """
        return self._frame._measure(self._name, self._frame._session._native.geometry_npoints, 0)

    @property
    def is_empty(self):
        """Unnamed public cuDF bool Series: EMPTY True, NULL/nonempty False.

        Preserve index dtype, name and ordered occurrences, including zero
        rows. Requires the original live Session; the result owns its storage.
        """
        return self._frame._measure(self._name, self._frame._session._native.geometry_is_empty, False)

    @property
    def area(self):
        """cuDF float64 planar area in squared coordinate units; missing NaN, EMPTY zero."""
        return self._frame._measure(self._name, self._frame._session._native.geometry_area)

    @property
    def centroid(self):
        """Unnamed planar XY Point GeoSeries, retaining source CRS and occurrence index.

        NULL stays NULL and EMPTY gives Point EMPTY. Geographic CRS emits
        UserWarning even for zero rows; coordinates are not transformed.
        Requires the original live Session; output owns retained native values
        and remains exportable after source release and Session close.
        """
        import warnings

        crs = self.crs
        if crs is not None and crs.is_geographic:
            warnings.warn("Centroid uses planar source coordinates for a geographic CRS.",
                          UserWarning, stacklevel=2)
        return self._frame._centroid(self._name)

    @property
    def envelope(self):
        """Unnamed planar XY envelopes retaining source CRS and occurrence index.

        Collapsed boxes yield Point or LineString. NULL and original EMPTY
        families and members are preserved. Copied extrema are exact, with
        numeric zero equality; ring start and winding are unspecified.
        Nonfinite Points raise a classified capability refusal.
        Requires the original live Session; retained output remains exportable
        after source release and Session close. No geographic warning or transform.
        """
        return self._frame._envelope(self._name)

    def buffer(self, distance, resolution=16, cap_style="round", join_style="round",
               mitre_limit=5.0, single_sided=False, **kwargs):
        """Unnamed planar XY polygonal GeoSeries in source-coordinate units.

        Preserve CRS and ordered index occurrences. Scalar NaN gives NULL,
        including EMPTY input; infinity raises ValueError on any present row.
        Admit round, two-sided buffers with integer resolution up to 65536;
        nonpositive signed Int32 resolution means one segment per quadrant.
        Geographic CRS warns except for Python int/float zero. Requires the
        original live Session; retained output survives Session closure.
        """
        import math
        import pandas as pd
        import cudf
        import warnings

        if isinstance(distance, (pd.Series, cudf.Series)):
            index = self._frame._attributes.index
            equal = (index.equals(distance.index) if isinstance(distance, cudf.Series)
                     else distance.index.equals(index.to_pandas()))
            if not equal:
                raise ValueError("distance index must match geometry occurrences")
        crs = self.crs
        if crs is not None and crs.is_geographic and not (
                isinstance(distance, (int, float)) and distance == 0):
            warnings.warn("Buffer uses planar source-coordinate units for a geographic CRS.",
                          UserWarning, stacklevel=2)
        if kwargs:
            raise TypeError("unexpected buffer keyword argument")
        resolution, gaps = _buffer_options(resolution, cap_style, join_style, mitre_limit, single_sided)
        distance = _distance_argument(distance, buffer=True)
        if not isinstance(distance, float):
            if not isinstance(distance, (pd.Series, cudf.Series)) and len(distance) not in (1, len(self)):
                raise ValueError("distance length must match geometry occurrences")
            gaps.append("scalar distance")
        if gaps:
            raise _profile("buffer profile does not admit " + ", ".join(gaps))
        if math.isinf(distance):
            source, physical = self._frame._column(self._name)
            if self._frame._session._native.geometry_has_present(source._native, physical):
                raise ValueError("infinite buffer distance with present geometry")
            distance = None
        elif math.isnan(distance):
            distance = None
        return self._frame._buffer(self._name, distance, resolution)

    @property
    def length(self):
        """cuDF float64 planar length in source units; NULL NaN, EMPTY/Point zero.

        LineString sums segments; Polygon/MultiPolygon include every ring and part. Preserve
        receiver index occurrences/name and return an unnamed Series.
        Geographic CRS warns even for zero rows; requires the original live Session.
        """
        import warnings

        crs = self.crs
        if crs is not None and crs.is_geographic:
            warnings.warn("Length uses planar source-coordinate units for a geographic CRS.",
                          UserWarning, stacklevel=2)
        return self._frame._measure(self._name, self._frame._session._native.geometry_length)

    @property
    def bounds(self):
        """cuDF minx/miny/maxx/maxy float64 columns in source-coordinate units.

        NULL/EMPTY give four NaNs; polygon bounds use exterior rings.
        Preserve receiver index occurrences and name. Requires the original
        live Session; the returned numeric table owns its storage.
        """
        result = self._frame._bounds(self._name).fillna(float("nan"))
        result.index = self.index
        result.columns.name = None
        return result

    def intersects(self, other, align=None):
        """Unnamed cuDF nonnullable bool Intersects; NULL/EMPTY/missing partners False.

        A scalar retains receiver occurrences and ignores align. A GeoSeries
        aligns homogeneous non-null integer/string labels: equal indexes pair
        positionally, unequal indexes expand ordered outer duplicate pairs.
        align=None warns on unequal indexes; True aligns without warning.
        False pairs equal lengths positionally and retains the left index.
        Positional pairs admit LineString with Point, Polygon or MultiPolygon.
        Unequal-label mapped pairs containing LineString raise a capability refusal.
        Both Series require equivalent CRS, equal stored SRIDs and the same original live Session.
        Returned values own their storage after input release and Session close.
        """
        if not isinstance(other, GeoSeries):
            return self._frame._scalar(self._name, other, self._frame._session._native.geometry_intersects)
        return self._paired(other, align, 'Intersects', self._frame._session._native.geometry_paired_intersects, False)

    def _paired(self, other, align, operation, submit, missing):
        import numpy as np
        from . import Result
        from ._geopandas import _crs

        frames = (self._frame, other._frame)
        if any(frame._session.closed for frame in frames):
            raise ValueError('the session is closed')
        if frames[0]._session._native is not frames[1]._session._native:
            raise _profile(f'{operation} operands require the same Session')
        operands = (frames[0]._values[self._name], frames[1]._values[other._name])
        columns = [source._native.geometry_metadata()[ordinal] for source, ordinal in operands]
        geometry_types = [column['value_type']['data']['detail'] for column in columns]
        states = [next(prop['value'] for prop in geometry_type['properties'] if prop['id'] == 'spatial:crs')
                  for geometry_type in geometry_types]
        if states[0]['state'] != states[1]['state']:
            raise _profile(f'{operation} operands require equivalent CRS declarations')
        crs = _crs(geometry_types[0])
        if crs != _crs(geometry_types[1]):
            raise _profile(f'{operation} operands require equivalent CRS declarations')
        is_distance = operation == 'Distance'
        if is_distance and any(
            family not in ('Point', 'Polygon', 'MultiPolygon')
            for geometry_type in geometry_types for family in geometry_type['families']
        ):
            raise _profile('Paired Distance requires Point or polygonal operands')
        positional_distance = is_distance and align is not None and not align
        if not positional_distance:
            index, a, b = _occurrence_alignment(self.index, other.index, align, operation)
        if is_distance and crs is not None and crs.is_geographic:
            import warnings

            warnings.warn("Distance uses planar source-coordinate units for a geographic CRS.",
                          UserWarning, stacklevel=3)
        if positional_distance:
            index, a, b = _occurrence_alignment(self.index, other.index, align, operation)
        sources = tuple(source._native for source, _ in operands)
        names = tuple(column['name'] for column in columns)
        if a is None:
            native = submit(sources[0], names[0], sources[1], names[1])
        else:
            selections = []
            for (_, ordinal), positions in zip(operands, (a, b)):
                table, _ = positions.astype('uint64').fillna(np.uint64(2**64 - 1)).to_frame().to_pylibcudf()
                selections.append((ordinal, *table.columns()[0].__arrow_c_device_array__()))
            native = frames[0]._session._native.geometry_mapped_paired(sources, names, tuple(selections), operation)
        result = Result(native).to_cudf()['value'].fillna(missing)
        result.index, result.name = index, None
        return result

    @property
    def total_bounds(self):
        """Host NumPy float64 [minx, miny, maxx, maxy] in source units.

        Ignore NULL/EMPTY; zero or absent bounds give four NaNs. Reduce native
        bounds on device and copy the four reduced values together. No geographic
        warning or transform. Requires the original live Session.
        """
        import numpy as np

        bounds = self._frame._bounds(self._name)
        if len(bounds) == 0:
            return np.full(4, np.nan, dtype="float64")
        # Nonempty Points can have valid NaN ordinates in native bounds.
        bounds = bounds.where(bounds == bounds)
        bounds["_group"] = np.int8(0)
        reduced = bounds.groupby("_group", sort=False).agg(
            {"minx": "min", "miny": "min", "maxx": "max", "maxy": "max"})
        return reduced.T[0].to_numpy(dtype="float64", na_value=np.nan)

    def within(self, other, align=None):
        """cuDF bool row-within-scalar; NULL/EMPTY False, boundary-only False.

        Preserve index occurrences and return an unnamed Series. Accept an
        owned XY Point/Polygon with SRID zero; scalar align is ignored.
        Requires a live Session; the returned values own their storage.
        """
        return self._frame._scalar(self._name, other, self._frame._session._native.geometry_within,
                                   extended=True)

    def contains(self, other, align=None):
        """cuDF bool row-contains-scalar; NULL/EMPTY False, boundary-only False.

        Preserve index occurrences and return an unnamed Series. Accept an
        owned XY Point/Polygon with SRID zero in receiver coordinates; scalar
        align is ignored. Requires the original live Session.
        """
        return self._frame._scalar(self._name, other, self._frame._session._native.geometry_contains,
                                   extended=True)

    def covers(self, other, align=None):
        """cuDF bool row-covers-scalar, including boundaries; NULL/EMPTY False.

        Preserve index occurrences and return an unnamed Series. Accept an
        owned XY Point/Polygon with SRID zero in receiver coordinates; scalar
        align is ignored. Requires the original live Session.
        """
        return self._frame._scalar(self._name, other, self._frame._session._native.geometry_covers,
                                   extended=True)

    def covered_by(self, other, align=None):
        """cuDF bool row-covered-by-scalar, including boundaries; NULL/EMPTY False.

        Return an unnamed nonnullable Series with the receiver's index
        occurrences, index dtype and index name. Accept an owned XY
        Point/Polygon, including EMPTY,
        with SRID zero in receiver coordinates; scalar align is ignored.
        Requires the original live Session, including zero rows. Returned
        values own their storage after source release and Session close.
        """
        return self._frame._scalar(self._name, other, self._frame._session._native.geometry_covered_by,
                                   extended=True)

    def touches(self, other, align=None):
        """cuDF bool row-touches-scalar; NULL/EMPTY False, interiors disjoint.

        Preserve occurrence index/name and return an unnamed Series. Accept an
        owned XY Point/Polygon with SRID zero in receiver coordinates; scalar
        align is ignored. Requires the original live Session.
        """
        return self._frame._scalar(self._name, other, self._frame._session._native.geometry_touches,
                                   extended=True)

    def disjoint(self, other, align=None):
        """cuDF bool row-disjoint-from-scalar; NULL False, present EMPTY True.

        Negate nullable native Intersects before missing-value presentation.
        Preserve occurrence index/name and return an unnamed Series. Accept
        an owned XY Point/Polygon with SRID zero in receiver coordinates;
        scalar align is ignored. Requires the original live Session.
        """
        return self._frame._scalar(self._name, other, self._frame._session._native.geometry_disjoint,
                                   extended=True)

    def distance(self, other, align=None):
        """cuDF float64 planar distance in coordinate units; NULL/EMPTY NaN.

        A GeoSeries uses the Intersects occurrence alignment and strict equivalent
        CRS/same live Session profile. Missing partners give NaN. Point, Polygon
        and MultiPolygon are admitted. Another family raises a frontend
        `missing_capability` at `input_load`. Geographic receiver CRS warns
        and coordinates remain planar. A scalar preserves the
        receiver index and ignores align; accept an owned XY Point/Polygon with
        SRID zero. Returned values own their storage after Session close.
        """
        if isinstance(other, GeoSeries):
            return self._paired(other, align, 'Distance',
                                self._frame._session._native.geometry_paired_distance, float("nan"))
        return self._frame._scalar(self._name, other, self._frame._session._native.geometry_distance,
                                   extended=True, missing=float("nan"))

    def dwithin(self, other, distance, align=None):
        """Unnamed cuDF bool mask of planar distance at most a scalar radius.

        Use source-coordinate units; NULL/EMPTY give False. Preserve index
        occurrences and name. Accept an owned SRID-zero XY Point/Polygon and
        finite numeric radius; scalar align is ignored. Native negative-radius
        errors follow row demand. Geographic CRS emits UserWarning. Requires
        the original live Session, including zero rows; results own storage.
        Positive cutoffs retain the native numerical band; zero is exact.
        """
        return self._frame._scalar(
            self._name, other, self._frame._session._native.geometry_dwithin,
            extended=True, radius=distance)

    def take(self, positions):
        return self._from_frame(self._frame.take(positions), self._name, result_name=self.name)

    def isna(self):
        """cuDF nonnullable bool mask: NULL True, present EMPTY False.

        Preserve exact index occurrences, index name and displayed Series name.
        Requires the original live Session, including zero rows. Returned
        values remain usable after source release and Session close.
        """
        result = self._frame._isna(self._name)
        result.index = self.index
        result.name = self.name
        return result

    isnull = isna

    def notna(self):
        """Complement of isna: NULL False, present EMPTY True; same ownership."""
        return ~self.isna()

    notnull = notna

    def dropna(self, *, axis=0, inplace=False, how=None, ignore_index=False):
        """Return present geometry occurrences, including EMPTY, in source order.

        how is unused. Preserve name and index unless ignore_index is true.
        Mutation is refused; native selection requires a live Session.
        """
        import cudf
        from pandas.api.types import is_bool

        _row_options(axis or 0, inplace, series=True)
        if ignore_index is not None and not is_bool(ignore_index):
            raise ValueError('ignore_index must be a bool')
        result = self._frame.dropna(subset=[self._name], inplace=inplace, ignore_index=ignore_index)
        if not len(self) and not ignore_index and isinstance(self.index, cudf.RangeIndex):
            result._attributes.index = cudf.RangeIndex(0, name=self.index.name)
        return self._from_frame(result, self._name, result_name=self.name)

    def drop_duplicates(self, *, keep='first', inplace=False, ignore_index=False):
        """Select exact-WKB classes, retaining name and index occurrences.

        Keep the first, last or no repeated occurrence; EMPTY is a value and
        NULLs form one class. Mutation is refused. Requires a live Session.
        """
        import cudf

        _row_options(0, inplace, series=True)
        if keep not in ('first', 'last', False):
            raise ValueError('keep must be either "first", "last" or False')
        result = self._frame.drop_duplicates([self._name], keep=keep, inplace=inplace)
        if ignore_index:
            result._attributes.index = cudf.RangeIndex(len(result))
        return self._from_frame(result, self._name, result_name=self.name)

    def __getitem__(self, mask):
        import cudf
        if not isinstance(mask, cudf.Series):
            _reject_host_selector(mask, self._frame._attributes.index)
            raise TypeError("GeoSeries selection requires a public cuDF Boolean mask")
        result = self._frame[mask]
        if not len(self) and isinstance(self.index, cudf.RangeIndex):
            result._attributes.index = cudf.RangeIndex(0, name=self.index.name)
        return self._from_frame(result, self._name, result_name=self.name)

    def to_arrow(self):
        """A host Table with this geometry and standard pandas index metadata."""
        return self._frame[[self._name]].to_arrow()

    def to_geopandas(self):
        return self._frame.to_geopandas()[self._name].rename(self.name)

    def __repr__(self):
        return f"GeoSeries(name={self.name!r}, rows={len(self)}, crs={self.crs!r})"


def _join_labels(left, right, how, lsuffix, rsuffix, attributes):
    columns = [list(left.columns), [name for name in right.columns if name not in attributes]]
    active = [left.active_geometry_name, right.active_geometry_name]
    columns[1 if how in ('inner', 'left') else 0].remove(active[1 if how in ('inner', 'left') else 0])
    for side, frame in enumerate((left, right)):
        geometries = (frame._geometry_names if isinstance(frame, GeoDataFrame)
                      else frame.select_dtypes(include='geometry').columns)
        if not any(name in columns[side] for name in geometries):
            active[side] = None
    reset_columns = [names.copy() for names in columns]
    reset = []
    for side, (frame, suffix) in enumerate(((left, lsuffix), (right, rsuffix))):
        label = frame.index.name
        if label is None:
            base = 'level_0' if 'index' in columns[side] else 'index'
            if base in columns[side]:
                raise ValueError('index reset label collides with its own column')
            label = f'index_{suffix}{"0" if base == "level_0" else ""}'
            if label in reset_columns[0] or label in reset_columns[1]:
                raise ValueError('generated index label collides with an input column')
        elif label in columns[side]:
            raise ValueError('index name collides with its own column')
        else:
            base = label
        reset_columns[side].insert(0, base)
        reset.append(label)
        columns[side].insert(0, label)
    overlap = set(columns[0]) & set(columns[1])
    if overlap and not lsuffix and not rsuffix:
        raise ValueError('overlapping columns require a suffix')
    renamed = [[f'{name}_{suffix}' if name in overlap and name != active[side] and suffix is not None
                else name for name in columns[side]]
               for side, suffix in enumerate((lsuffix, rsuffix))]
    retained = 0 if how in ('inner', 'left') else 1
    if (sum(names.count(active[retained]) for names in renamed) > 1
            or renamed[retained][0] == renamed[1 - retained][0]):
        raise ValueError('join duplicates the retained geometry or reset-index label')
    return columns, renamed


def sjoin(left_df, right_df, how='inner', predicate='intersects', lsuffix='left', rsuffix='right',
          distance=None, on_attribute=None, **kwargs):
    """Return eager inner/left Intersects rows in left occurrence order.

    Matching partners form a bag within each left occurrence. Both frames must
    use the same live Session and equal canonical active CRS. Retain the left
    active geometry and all secondary geometry, source CRS and public cuDF
    payload. Duplicate index labels are occurrences; unmatched right values
    are missing. Output owns its values after input release and Session close;
    further computation requires that Session. Other valid workflows raise a
    classified missing-capability QueryError.
    """
    _require_eager_dependencies()
    import sys
    import cudf
    from . import Result

    if kwargs:
        raise TypeError(f'unexpected sjoin argument: {next(iter(kwargs))}')
    host = sys.modules.get('geopandas')
    operands = (left_df, right_df)
    for frame in operands:
        if not (isinstance(frame, GeoDataFrame) or host is not None and isinstance(frame, host.GeoDataFrame)):
            raise ValueError('sjoin operands must be GeoDataFrames')
    if how not in ('inner', 'left', 'right'):
        raise ValueError('how must be inner, left or right')
    for frame in operands:
        _ = frame.geometry
    attributes = (list(on_attribute) if isinstance(on_attribute, (list, tuple)) else
                  [] if on_attribute is None else [on_attribute])
    for name in attributes:
        if name not in left_df.columns or name not in right_df.columns:
            raise ValueError('on_attribute column is absent')
        if name in (left_df.active_geometry_name, right_df.active_geometry_name):
            raise ValueError('on_attribute cannot select active geometry')
    indexed = left_df if predicate == 'within' else right_df
    valid = (None, 'intersects', 'within', 'contains', 'overlaps', 'crosses', 'touches',
             'covers', 'covered_by', 'contains_properly', 'dwithin')
    needs_presence = predicate not in valid or distance is not None or predicate == 'dwithin'
    if needs_presence:
        if isinstance(indexed, GeoDataFrame):
            source, physical = indexed._column(indexed._active)
            empty = Result(indexed._session._native.geometry_is_empty(source._native, physical)).to_cudf()[physical]
            present = bool((~empty.fillna(True)).any())
        else:
            present = bool((~(indexed.geometry.isna() | indexed.geometry.is_empty)).any())
        if present:
            if predicate not in valid:
                raise ValueError('unknown spatial predicate')
            if predicate == 'dwithin' and distance is None:
                raise ValueError('dwithin requires distance')
            if predicate != 'dwithin' and distance is not None:
                raise ValueError('distance requires dwithin')
    original, renamed = _join_labels(left_df, right_df, how, lsuffix, rsuffix, attributes)
    if any(not isinstance(frame, GeoDataFrame) for frame in operands):
        raise _profile('sjoin requires eager cuGeo GeoDataFrames')
    if (how not in ('inner', 'left') or predicate != 'intersects' or on_attribute is not None
            or any(suffix is not None and not isinstance(suffix, str) for suffix in (lsuffix, rsuffix))):
        raise _profile('sjoin admits inner/left Intersects without on_attribute and with text/None suffixes')
    names = renamed[0][1:] + renamed[1]
    if len(set(names)) != len(names) or any(not isinstance(name, str) for name in names):
        raise _profile('sjoin output column labels must be unique text')
    states = [next(prop['value'] for prop in frame._metadata(frame._active)['value_type']['data']['detail']['properties']
                   if prop['id'] == 'spatial:crs') for frame in operands]
    if states[0]['state'] != states[1]['state'] or left_df.crs != right_df.crs:
        raise _profile('sjoin requires equal canonical active CRS declarations')
    left_source, left_physical = left_df._column(left_df._active)
    right_source, right_physical = right_df._column(right_df._active)
    ranks = Result(left_df._session._native.geometry_join(
        left_source._native, left_physical, right_source._native, right_physical, how == 'left')).to_cudf()
    return _join_assemble(left_df, right_df, original, renamed, ranks)


def _join_assemble(left_df, right_df, original, renamed, ranks, distance_col=None):
    import cudf
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    names = renamed[0][1:] + renamed[1]
    ranks = ranks.sort_values('left').reset_index(drop=True)
    left_map, right_map = ranks['left'] - 1, ranks['right'] - 1
    left = left_df._take(left_map, left_df._attributes.take(left_map).reset_index(drop=True))
    right_data = cudf.DataFrame({i + 1: right_df._attributes[name].reset_index(drop=True)
                                for i, name in enumerate(right_df._attributes.columns)})
    index_slot = len(right_df._attributes.columns) + 1
    right_data[index_slot] = cudf.Series(right_df.index).reset_index(drop=True)
    right_data = cudf.concat([right_data, cudf.DataFrame({
        name: (cudf.Series.from_arrow(pa.nulls(1, type=pa.timestamp(column.dtype.unit, tz=str(column.dtype.tz))))
               if isinstance(column.dtype, pd.DatetimeTZDtype) else cudf.Series([None], dtype=column.dtype))
        for name, column in right_data.items()
    })], ignore_index=True)
    gathered = right_data.take(right_map.fillna(len(right_df))).reset_index(drop=True)
    right_columns = [name for name in right_df._columns if name != right_df._active]
    right = GeoDataFrame._from_parts(right_df._attributes, right_df._values, right_columns, None,
        right_df._session, pa.schema([right_df._schema.field(name) for name in right_columns],
                                    metadata=right_df._schema.metadata))
    right = right._take(right_map.astype('uint64').fillna(np.uint64(2**64 - 1)),
        cudf.DataFrame({name: gathered[i + 1] for i, name in enumerate(right_df._attributes.columns)},
                       index=cudf.RangeIndex(len(right_map))))
    exposed_index = gathered[index_slot]
    if right_map.null_count and exposed_index.dtype.kind in 'iu':
        exposed_index = exposed_index.astype('float64')
    payload, values, fields = {}, {}, []
    for side, frame in enumerate((left, right)):
        for position, (before, after) in enumerate(zip(original[side], renamed[side])):
            if side == 0 and position == 0:
                continue
            if side == 1 and position == 0:
                payload[after] = exposed_index
                fields.append(pa.field(after, pa.from_numpy_dtype(exposed_index.dtype)
                                       if exposed_index.dtype.kind != 'O' else pa.large_string()))
            elif before in frame._values:
                values[after] = frame._values[before]
                fields.append(frame._schema.field(before).with_name(after))
            else:
                payload[after] = frame._attributes[before].reset_index(drop=True)
                fields.append(frame._schema.field(before).with_name(after))
    if distance_col is not None:
        values.pop(distance_col, None)
        payload[distance_col] = ranks['distance']
        if distance_col not in names:
            names.append(distance_col)
            fields.append(pa.field(distance_col, pa.float64()))
        else:
            fields = [pa.field(name, pa.float64()) if name == distance_col else field
                      for name, field in zip(names, fields)]
    output = cudf.DataFrame(payload, index=cudf.RangeIndex(len(ranks)))
    output.index = left_df.index.take(left_map)
    if not len(ranks) and left_df.index.dtype.kind == 'i':
        output.index = cudf.RangeIndex(0)
    output.index.name = None if left_df.index.name is None else renamed[0][0]
    return GeoDataFrame._from_parts(output, values, names, left_df._active, left_df._session,
                                    pa.schema(fields, metadata=left_df._schema.metadata))


def sjoin_nearest(left_df, right_df, how='inner', max_distance=None, lsuffix='left', rsuffix='right',
                  distance_col=None, exclusive=False):
    """Return planar XY inner/left exact-native minimum-distance partners.

    Inputs use the same live Session and equal canonical active CRS. NULL/EMPTY
    never matches. Cutoff is an optional positive finite scalar, inclusive in
    source-coordinate units. All exact native ties and duplicate occurrences
    survive, in left occurrence order, partners as a bag. A demanded unresolved
    distance at or above FLT_MAX raises a classified missing capability.
    Left completion, payload, geometry metadata and lifetime follow sjoin.
    """
    import math
    import sys
    import cudf
    import numpy as np
    from . import Result

    host = sys.modules.get('geopandas')
    operands = (left_df, right_df)
    for frame in operands:
        if not (isinstance(frame, GeoDataFrame) or host is not None and isinstance(frame, host.GeoDataFrame)):
            raise ValueError('sjoin_nearest operands must be GeoDataFrames')
    if how not in ('inner', 'left', 'right'):
        raise ValueError('how must be inner, left or right')
    for frame in operands:
        _ = frame.geometry
    argument_error = None
    try:
        if max_distance is not None:
            if not np.isscalar(max_distance):
                raise ValueError('max_distance must be scalar')
            if max_distance <= 0:
                raise ValueError('max_distance must be positive')
        if not np.isscalar(exclusive) or exclusive not in (False, True):
            raise ValueError('exclusive must be a bool')
    except (TypeError, ValueError) as error:
        argument_error = error
    if argument_error is not None:
        present = bool((~(right_df.geometry.isna() | right_df.geometry.is_empty)).any())
        if present:
            raise argument_error
        raise _profile('nearest arguments are unselected over an empty indexed domain')
    original, renamed = _join_labels(left_df, right_df, how, lsuffix, rsuffix, [])
    if any(not isinstance(frame, GeoDataFrame) for frame in operands):
        raise _profile('sjoin_nearest requires eager cuGeo GeoDataFrames')
    if isinstance(distance_col, list) and distance_col:
        raise _profile('distance_col requires a text label')
    if (how not in ('inner', 'left') or exclusive
            or max_distance is not None and not math.isfinite(max_distance)
            or any(suffix is not None and not isinstance(suffix, str) for suffix in (lsuffix, rsuffix))
            or distance_col is not None and not isinstance(distance_col, (str, list))):
        raise _profile('sjoin_nearest admits inner/left, finite cutoff, text distance column and exclusive=False')
    names = renamed[0][1:] + renamed[1]
    if len(set(names)) != len(names) or any(not isinstance(name, str) for name in names):
        raise _profile('sjoin_nearest output column labels must be unique text')
    if distance_col == left_df._active:
        raise _profile('distance_col cannot replace a retained geometry')
    if left_df._session.closed:
        raise ValueError('the session is closed')
    states = [next(prop['value'] for prop in frame._metadata(frame._active)['value_type']['data']['detail']['properties']
                   if prop['id'] == 'spatial:crs') for frame in operands]
    if states[0]['state'] != states[1]['state'] or left_df.crs != right_df.crs:
        raise _profile('sjoin_nearest requires equal canonical active CRS declarations')
    if left_df.crs is not None and left_df.crs.is_geographic:
        raise _profile('sjoin_nearest requires planar projected or unknown source CRS')
    left_source, left_physical = left_df._column(left_df._active)
    right_source, right_physical = right_df._column(right_df._active)
    ranks = Result(left_df._session._native.geometry_nearest(
        left_source._native, left_physical, right_source._native, right_physical, max_distance)).to_cudf()
    if how == 'left':
        ranks = cudf.DataFrame({'left': cudf.Series(cudf.RangeIndex(1, len(left_df) + 1))}).merge(
            ranks, on='left', how='left')
        ranks['right'] = ranks['right'].astype('int64')
    if isinstance(distance_col, list):
        if len(ranks):
            raise ValueError('distance_col must be a single column label')
        raise _profile('distance_col is unselected over an empty result')
    return _join_assemble(left_df, right_df, original, renamed, ranks, distance_col)
