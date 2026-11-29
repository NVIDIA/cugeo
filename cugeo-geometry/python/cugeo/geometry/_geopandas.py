# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host presentation of retained Geometry outputs through qualified consumers."""

import json

from . import _missing_capability, _pandas_frame, _rust


def _refuse(detail):
    return _missing_capability("to_geopandas: " + detail)


def _crs(facts):
    properties = [prop for prop in facts["properties"] if prop["id"] == "spatial:crs"]
    if len(properties) != 1 or properties[0].get("definition_digest") != _rust.CRS_DEFINITION_DIGEST:
        raise _refuse("unrecognized canonical CRS property")
    state = properties[0]["value"]
    if state in ({"state": "Absent"}, {"state": "Unknown"}, {"state": "Uniform", "value": None}):
        return None
    if state.get("state") != "Uniform" or (state.get("value") or {}).get("kind") != "Crs":
        raise _refuse("CRS requires an absent, unknown or uniform declaration")
    value = state["value"]["value"]
    from cugeo.proj import CRS

    if value["kind"] == "Authority":
        return CRS.from_authority(value["authority"], value["code"])
    if value["kind"] == "Definition" and value["format"] in ("PROJ", "PROJJSON", "WKT"):
        return CRS.from_string(value["text"])
    raise _refuse("opaque CRS declarations are outside the qualified profile")


def _geometry_fields(type_metadata):
    fields = []
    for ordinal, value_type in enumerate(type_metadata):
        data = value_type["data"]
        if data["kind"] != "Geometry":
            continue
        facts = data["detail"]
        if facts["axes"] != ["XY"]:
            raise _refuse("Geometry requires XY axes")
        _crs(facts)
        fields.append((ordinal, facts))
    return fields


def geometry_field(field, value_type):
    """Publish the column's canonical source CRS through GeoArrow metadata.

    Interpretation and full-definition export belong to cugeo.proj. Unknown
    declarations use explicit null; absent declarations retain their state.
    """
    facts = value_type["data"]["detail"]
    crs = _crs(facts)
    state = next(prop["value"]["state"] for prop in facts["properties"] if prop["id"] == "spatial:crs")
    metadata = dict(field.metadata or {})
    if crs is not None or state == "Unknown":
        if metadata.get(b"spatial-cudf.geometry-encoding") == b"ewkb":
            metadata[b"ARROW:extension:name"] = b"geoarrow.wkb"
        metadata[b"ARROW:extension:metadata"] = json.dumps({"crs": None if crs is None else crs.to_dict(projjson=True)}).encode()
    if state == "Absent":
        metadata[b"spatial-cudf.geometry-crs-state"] = b"absent"
    return field.with_metadata(metadata)


def _consumers():
    import geopandas
    import pyarrow
    import shapely

    if ((geopandas.__version__, shapely.__version__, pyarrow.__version__)
            != ("1.1.4", "2.1.2", "25.0.1")
            or shapely.geos_version != (3, 13, 1)
            or shapely.geos_capi_version != (1, 19, 2)):
        raise _refuse("requires GeoPandas 1.1.4, Shapely 2.1.2, PyArrow 25.0.1 "
                      "and loaded GEOS 3.13.1/CAPI 1.19.2")
    return geopandas, pyarrow, shapely


def _layout(field, facts, pa):
    metadata = field.metadata or {}
    extension = metadata.get(b"ARROW:extension:name")
    encoding = metadata.get(b"spatial-cudf.geometry-encoding")
    if extension is not None:
        try:
            spatial = json.loads(metadata.get(b"ARROW:extension:metadata", b"{}"))
        except (ValueError, UnicodeDecodeError):
            raise _refuse("unrecognized GeoArrow metadata") from None
        if (not isinstance(spatial, dict) or set(spatial) - {"crs", "crs_type", "edges"}
                or spatial.get("edges", "planar") != "planar"):
            raise _refuse("GeoArrow metadata outside the qualified planar profile")
        expected = _crs(facts)
        declared = spatial.get("crs")
        if expected is None:
            if declared is not None:
                raise _refuse("published CRS disagrees with canonical unknown/absent metadata")
        else:
            if declared is None or spatial.get("crs_type") == "srid":
                raise _refuse("published CRS lacks a full admitted declaration")
            from cugeo.proj import CRS
            if CRS.from_user_input(declared) != expected:
                raise _refuse("published CRS disagrees with its canonical source definition")

    # WKB/EWKB qualifies all seven canonical XY families, including open facts.
    families = {"Point", "LineString", "Polygon", "MultiPoint", "MultiLineString",
                "MultiPolygon", "GeometryCollection"}
    if not set(facts["families"]) <= families:
        raise _refuse("unqualified possible geometry family")
    if pa.types.is_large_binary(field.type):
        if extension == b"geoarrow.wkb" and encoding in (None, b"ewkb"):
            return "wkb"
        if extension is None and encoding == b"ewkb":
            return "wkb"
        raise _refuse("unqualified binary geometry publication")

    # Native LineString loses all-NULL input; MultiPoint loses EMPTY members;
    # MultiPolygon can crash on EMPTY members. GeometryCollection is unqualified.
    nesting = {b"geoarrow.point": (), b"geoarrow.polygon": ("vertices", "rings"),
               b"geoarrow.multilinestring": ("vertices", "linestrings")}
    if extension not in nesting or encoding is not None:
        raise _refuse("unqualified native geometry family or layout")
    expected = pa.struct([pa.field(axis, pa.float64(), nullable=False)
                          for axis in ("x", "y")])
    for name in nesting[extension]:
        expected = pa.large_list(pa.field(name, expected, nullable=False))
    if not field.type.equals(expected):
        raise _refuse("unqualified native coordinate/list profile")
    return "arrow"


def _ewkb_rows_name_an_srid(column, np):
    """Whether a present EWKB row of ``column`` (a large_binary Arrow column)
    sets the SRID flag of its top-level type word. Member records carry none."""
    for chunk in column.chunks:
        offsets = np.frombuffer(chunk.buffers()[1], dtype=np.int64)[
            chunk.offset:chunk.offset + len(chunk) + 1]
        if chunk.buffers()[2] is None:
            continue
        data = np.frombuffer(chunk.buffers()[2], dtype=np.uint8)
        starts = offsets[:-1]
        rows = (offsets[1:] - starts >= 5) & chunk.is_valid().to_numpy(zero_copy_only=False)
        starts = starts[rows]
        flag = np.where(data[starts] == 1, data[starts + 4], data[starts + 1])
        if (flag & 0x20).any():
            return True
    return False


def convert(result, active):
    _geometry_fields(result.type_metadata)
    _consumers()
    return convert_table(result.to_arrow(), result.type_metadata, active)


def convert_table(table, type_metadata, active):
    """Convert a published host Arrow table with canonical ValueType metadata.

    Callers importing Arrow must validate canonical CRS before that import;
    this entry checks it again before consumer construction. ``active`` is
    the ordinal selected against the canonical fields by the caller.
    """
    fields = _geometry_fields(type_metadata)
    geopandas, pa, shapely = _consumers()
    layouts = [(ordinal, facts, _layout(table.schema.field(ordinal), facts, pa))
               for ordinal, facts in fields]
    import numpy
    for ordinal, facts, layout in layouts:
        rows_crs = any(prop["id"] == "spatial:crs" and prop["value"] == {"state": "Unknown"}
                       for prop in facts["properties"])
        if rows_crs and layout == "wkb" and _ewkb_rows_name_an_srid(table.column(ordinal), numpy):
            raise _refuse("EWKB rows that name an SRID")
    try:
        frame = _pandas_frame(table).reset_index(drop=True)
        metadata = frame.attrs.copy()
        for ordinal, facts, layout in layouts:
            name = table.schema.field(ordinal).name
            if layout == "wkb":
                crs = _crs(facts)
                array = geopandas.GeoSeries.from_wkb(table.column(ordinal),
                    crs=None if crs is None else crs.to_wkt("WKT2_2019")).array
            else:
                array = geopandas.GeoDataFrame.from_arrow(
                    table.select([ordinal]), geometry=name)[name].array
            frame.isetitem(ordinal, array)
        frame = geopandas.GeoDataFrame(frame, geometry=table.column_names[active], crs=None)
        frame.attrs.update(metadata)
        return frame
    except (pa.ArrowMemoryError, pa.ArrowCapacityError) as error:
        raise _rust.resource_limit_error(
            "to_geopandas: consumer resource limit",
            isinstance(error, pa.ArrowMemoryError)) from error
    except (ValueError, TypeError, pa.ArrowException, shapely.errors.GEOSException) as error:
        raise _refuse("consumer cannot preserve the published geometry layout") from error
