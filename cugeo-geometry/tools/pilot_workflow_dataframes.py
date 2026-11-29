# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GeoPandas implementations of the pilot workflows' complete forms.

Used only by `pilot_workflow_timing.py`'s engine children, in the `pilot-engines` dependency group.
`GEOPANDAS[workflow](paths, case)` reads the workflow's input tables from `paths` (table name ->
GeoParquet path) and returns the complete form's result as host Arrow: the columns, names and types of the PostGIS SQL's final SELECT, geometry as WKB bytes
in the `geom` (or copied `geometry`) column. Each reproduces the SQL's meaning: NULL geometry
never matches a predicate, ST_CollectionExtract(g, 3) is `_polygons`, ST_Buffer's
'quad_segs=8' is `quad_segs=8`, aggregate ST_Union is `shapely.union_all`. `case` carries the
parameters the SQL takes from its case (`inset_fraction`, `radius`, `threshold`, `name`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

POLYGONAL = ("Polygon", "MultiPolygon")


def _read(paths, table):
    import geopandas
    frame = geopandas.read_parquet(paths[table])
    return frame, pq.read_schema(paths[table])


def _out(columns, schema=None):
    """Arrow table of `columns` (name -> (values, type or source field name)); a geometry array
    becomes WKB bytes."""
    import shapely
    arrays, names = [], []
    for name, (values, kind) in columns.items():
        if kind == "geometry":
            arrays.append(pa.array(shapely.to_wkb(np.asarray(values, dtype=object), byte_order=1), pa.binary()))
        else:
            kind = schema.field(kind).type if isinstance(kind, str) else kind
            arrays.append(pa.array(values if isinstance(values, list) else np.asarray(values), kind))
        names.append(name)
    return pa.Table.from_arrays(arrays, names=names)


def _polygons(geometries):
    """ST_CollectionExtract(g, 3) of each geometry: polygonal ones unchanged, a collection's
    polygons as one MultiPolygon, anything else POLYGON EMPTY; NULL stays NULL."""
    import shapely
    out = np.array(geometries, dtype=object)
    for index, geometry in enumerate(out):
        if geometry is None or geometry.geom_type in POLYGONAL:
            continue
        if geometry.geom_type == "GeometryCollection":
            parts = [p for member in shapely.get_parts(geometry) for p in shapely.get_parts(member)
                     if p.geom_type == "Polygon"]
            out[index] = shapely.MultiPolygon(parts)
        else:
            out[index] = shapely.Polygon()
    return out


def _nonempty(geometries):
    import shapely
    return ~shapely.is_missing(geometries) & ~shapely.is_empty(geometries)


def _polygonal(geometries):
    import shapely
    return np.isin(shapely.get_type_id(geometries), (3, 6))


def _pairs(left, right):
    """Index pairs (i, j) with left[i] intersecting right[j], NULL never matching."""
    import shapely
    tree = shapely.STRtree(right)
    i, j = tree.query(left, predicate="intersects")
    return i, j


def _any(left, right):
    """Whether each left geometry intersects some right geometry."""
    import shapely
    hit = np.zeros(len(left), dtype=bool)
    if len(right):
        hit[np.unique(shapely.STRtree(right).query(left, predicate="intersects")[0])] = True
    return hit


def _grouped(keys):
    """The distinct `keys`, sorted, and for each the indices of its rows, in one sort."""
    groups, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if not len(groups):
        return groups, []
    return groups, np.split(np.argsort(inverse, kind="stable"), np.cumsum(counts)[:-1])


def _study(geometries, inset):
    """ST_MakeEnvelope of the inset envelope of the nonempty geometries, ring as PostGIS writes it."""
    import shapely
    xmin, ymin, xmax, ymax = shapely.total_bounds(geometries[_nonempty(geometries)])
    x0, y0 = xmin + (xmax - xmin) * inset, ymin + (ymax - ymin) * inset
    x1, y1 = xmax - (xmax - xmin) * inset, ymax - (ymax - ymin) * inset
    return shapely.Polygon([(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)])


def _union(geometries):
    """Aggregate ST_Union: NULL over no non-NULL input."""
    import shapely
    present = geometries[~shapely.is_missing(geometries)]
    return shapely.union_all(present) if len(present) else None


def _clip(frame, study, key):
    """`key` and ST_CollectionExtract(ST_Intersection(g, study), 3) of the rows intersecting study."""
    import shapely
    hit = shapely.intersects(frame.geometry.values, study)
    return frame[key].values[hit], _polygons(shapely.intersection(frame.geometry.values[hit], study))


def parcel(paths, case):
    import shapely
    parcels, _ = _read(paths, "parcels")
    zones, schema = _read(paths, "zones")
    ids, clipped = _clip(parcels, _study(parcels.geometry.values, case["inset_fraction"]), "parcel_id")
    keep = _nonempty(clipped)
    ids, clipped = ids[keep], clipped[keep]
    i, j = _pairs(clipped, zones.geometry.values)
    geom = _polygons(shapely.intersection(clipped[i], zones.geometry.values[j]))
    keep = _nonempty(geom)
    return _out({"parcel_id": (ids[i][keep], pa.int64()), "zone_id": (zones.zone_id.values[j][keep], pa.int64()),
                 "zone_type": (zones.zone_type.values[j][keep], "zone_type"), "geom": (geom[keep], "geometry")},
                schema)


def _developable(paths, case):
    import shapely
    parcels, _ = _read(paths, "parcels")
    exclusions, _ = _read(paths, "exclusion_zones")
    ids, clipped = _clip(parcels, _study(parcels.geometry.values, case["inset_fraction"]), "parcel_id")
    excluded = _union(exclusions.geometry.values)
    remaining = (np.full(len(clipped), None, dtype=object) if excluded is None
                 else shapely.difference(clipped, excluded))
    return ids, remaining


def site(paths, case):
    import shapely
    transit, _ = _read(paths, "transit")
    ids, suitable = _developable(paths, case)
    buffers = shapely.buffer(transit.geometry.values, 200.0, quad_segs=8)
    keep = _nonempty(suitable) & _any(suitable, buffers)
    return _out({"parcel_id": (ids[keep], pa.int64()), "geom": (suitable[keep], "geometry")})


def redevelopment(paths, case):
    import shapely
    transit, _ = _read(paths, "transit")
    zones, schema = _read(paths, "zones")
    ids, developable = _developable(paths, case)
    buffers = shapely.buffer(transit.geometry.values, 150.0, quad_segs=8)
    candidates = developable[_nonempty(developable) & _any(developable, buffers)]
    i, j = _pairs(candidates, zones.geometry.values)
    fragments = _polygons(shapely.intersection(candidates[i], zones.geometry.values[j]))
    keep = _nonempty(fragments)
    zone_type, fragments = zones.zone_type.values[j][keep], fragments[keep]
    groups, rows = _grouped(zone_type)
    return _out({"zone_group": ([str(g) for g in groups], pa.string()), "zone_type": (groups, "zone_type"),
                 "geom": ([shapely.union_all(fragments[r]) for r in rows], "geometry")}, schema)


def flood(paths, case):
    import shapely
    buildings, schema = _read(paths, "buildings")
    zones, _ = _read(paths, "flood_zones")
    repaired = shapely.make_valid(buildings.geometry.values)
    keep = _any(repaired, zones.geometry.values)
    return _out({"building_id": (buildings.building_id.values[keep], pa.int64()),
                 "occupants": (buildings.occupants.values[keep], "occupants"),
                 "geom": (shapely.buffer(shapely.centroid(repaired[keep]), case["radius"], quad_segs=8),
                          "geometry")}, schema)


def insurance(paths, case):
    import shapely
    parcels, schema = _read(paths, "parcels")
    zones, zone_schema = _read(paths, "flood_zones")
    admin, _ = _read(paths, "admin_boundary")
    clipped = shapely.intersection(parcels.geometry.values, _union(admin.geometry.values))
    area = shapely.area(clipped)
    keep = _polygonal(clipped) & (area > 0)
    rows, clipped, area = np.flatnonzero(keep), clipped[keep], area[keep]
    i, j = _pairs(clipped, zones.geometry.values)
    wet = shapely.intersection(clipped[i], zones.geometry.values[j])
    for index in np.flatnonzero(shapely.get_type_id(wet) == 7):
        wet[index] = shapely.union_all(_polygons([wet[index]])[0])
    keep = _polygonal(wet) & _nonempty(wet)
    i, j, wet = i[keep], j[keep], wet[keep]
    wet_area = shapely.area(wet)
    ratio = wet_area / area[i]
    keep = ratio >= case["threshold"]
    i, j, wet, wet_area, ratio = i[keep], j[keep], wet[keep], wet_area[keep], ratio[keep]
    parcel_id = parcels.parcel_id.values[rows][i]
    order = np.lexsort((zones.zone_id.values[j], -ratio, parcel_id))
    first = order[np.r_[True, parcel_id[order][1:] != parcel_id[order][:-1]]] if len(order) else order
    return _out({"parcel_id": (parcel_id[first], pa.int64()),
                 "policy_class": (parcels.policy_class.values[rows][i][first], schema.field("policy_class").type),
                 "parcel_area": (area[i][first], pa.float64()),
                 "zone_id": (zones.zone_id.values[j][first], pa.int64()),
                 "zone_type": (zones.zone_type.values[j][first], zone_schema.field("zone_type").type),
                 "geom": (wet[first], "geometry"), "wet_area": (wet_area[first], pa.float64()),
                 "flood_ratio": (ratio[first], pa.float64())})


def zip_counts(paths, case):
    import shapely
    zips, schema = _read(paths, "zips")
    states, _ = _read(paths, "states")
    stops, _ = _read(paths, "stops")
    states = states[states.stusps.values == case["name"]]
    points = shapely.points(zips.intptlon10.values, zips.intptlat10.values)
    tree = shapely.STRtree(states.geometry.values)
    i, j = tree.query(points, predicate="within")
    selected = zips.iloc[i]
    _, z = shapely.STRtree(selected.geometry.values).query(stops.geometry.values, predicate="within")
    grouped = pd.Series(selected.zcta5ce10.values[z]).value_counts()
    counts = pd.Series(selected.zcta5ce10.values).map(grouped).fillna(0).astype("int64").values
    return _out({"zcta5ce10": (selected.zcta5ce10.values, pa.string()),
                 "intptlon10": (selected.intptlon10.values, pa.float64()),
                 "intptlat10": (selected.intptlat10.values, pa.float64()),
                 "stusps": (states.stusps.values[j], pa.string()),
                 "geometry": (selected.geometry.values, "geometry"),
                 "stop_count": (counts, pa.int64())}, schema)


def network(paths, case):
    import shapely
    lines, _ = _read(paths, "network")
    admin, _ = _read(paths, "admin_boundary")
    if not len(lines):
        return _out({"group": ([], pa.int64()), "segment_id": ([], pa.int64()), "geom": ([], "geometry")})
    grouped = _union(shapely.buffer(lines.geometry.values, 25.0, quad_segs=8))
    mask = _union(admin.geometry.values)
    selected = bool(shapely.intersects(grouped, mask))
    clip = [shapely.intersection(grouped, mask)] if selected else []
    return _out({"group": ([0] * len(clip), pa.int64()),
                 "segment_id": ([lines.segment_id.min()] * len(clip), pa.int64()), "geom": (clip, "geometry")})


def transit(paths, case):
    import shapely
    admin, _ = _read(paths, "admin_boundary")
    buildings, _ = _read(paths, "buildings")
    parcels, _ = _read(paths, "parcels")
    stations, _ = _read(paths, "transit")
    mask = _union(admin.geometry.values)
    hit = shapely.intersects(buildings.geometry.values, mask)
    clipped = shapely.intersection(buildings.geometry.values[hit], mask)
    clipped = clipped[~shapely.is_empty(clipped)]
    unserved = clipped[~_any(clipped, shapely.buffer(stations.geometry.values, 125.0, quad_segs=8))]
    gaps = shapely.buffer(shapely.centroid(unserved), 35.0, quad_segs=8)
    i, j = _pairs(gaps, parcels.geometry.values)
    geom = shapely.intersection(gaps[i], parcels.geometry.values[j])
    keep = _nonempty(geom) & _polygonal(geom)
    return _out({"parcel_id": (parcels.parcel_id.values[j][keep], pa.int64()), "geom": (geom[keep], "geometry")})


def corridor(paths, case):
    import shapely
    lines, _ = _read(paths, "network")
    admin, _ = _read(paths, "admin_boundary")
    vegetation, schema = _read(paths, "vegetation")
    zones, _ = _read(paths, "flood_zones")
    columns = {"veg_id": ([], pa.int64()), "species": ([], "species"), "zone_id": ([], pa.int64()),
               "geom": ([], "geometry")}
    corridor = _union(shapely.buffer(lines.geometry.values, 18.0, quad_segs=8)) if len(lines) else None
    mask = _union(admin.geometry.values)
    if corridor is None or mask is None or not shapely.intersects(corridor, mask):
        return _out(columns, schema)
    area = shapely.intersection(corridor, mask)
    if area.geom_type not in POLYGONAL:
        return _out(columns, schema)
    hit = shapely.intersects(vegetation.geometry.values, area)
    inside = _polygons(shapely.intersection(vegetation.geometry.values[hit], area))
    keep = _nonempty(inside)
    rows, inside = np.flatnonzero(hit)[keep], inside[keep]
    i, j = _pairs(inside, zones.geometry.values)
    geom = _polygons(shapely.intersection(inside[i], zones.geometry.values[j]))
    keep = _nonempty(geom)
    return _out({"veg_id": (vegetation.veg_id.values[rows][i][keep], pa.int64()),
                 "species": (vegetation.species.values[rows][i][keep], "species"),
                 "zone_id": (zones.zone_id.values[j][keep], pa.int64()), "geom": (geom[keep], "geometry")}, schema)


def vegetation(paths, case):
    import shapely
    lines, _ = _read(paths, "lines")
    vegetation, schema = _read(paths, "vegetation")
    columns = {"veg_id": ([], pa.int64()), "veg_class": ([], "veg_class"), "geom": ([], "geometry")}
    dissolved = _union(shapely.buffer(lines.geometry.values, 10.0, quad_segs=8)) if len(lines) else None
    if dissolved is None:
        return _out(columns, schema)
    corridor = shapely.make_valid(dissolved)
    repaired = shapely.make_valid(vegetation.geometry.values)
    hit = shapely.intersects(repaired, corridor)
    geom = _polygons(shapely.intersection(repaired[hit], corridor))
    keep = _nonempty(geom)
    return _out({"veg_id": (vegetation.veg_id.values[hit][keep], pa.int64()),
                 "veg_class": (vegetation.veg_class.values[hit][keep], "veg_class"),
                 "geom": (geom[keep], "geometry")}, schema)


def retail(paths, case):
    import shapely
    parcels, _ = _read(paths, "parcels")
    transit, _ = _read(paths, "transit")
    lines, _ = _read(paths, "network")
    pois, _ = _read(paths, "pois")
    geometry = parcels.geometry.values
    keep = _polygonal(geometry) & np.isin(parcels.parcel_id.values % 5, (0, 1, 2))
    ids, candidates = parcels.parcel_id.values[keep], geometry[keep]
    frontage = _union(shapely.buffer(lines.geometry.values, 45.0, quad_segs=8))
    competitors = shapely.buffer(pois.geometry.values[pois.poi_type.values == 1], 90.0, quad_segs=8)
    keep = (_any(candidates, shapely.buffer(transit.geometry.values, 120.0, quad_segs=8))
            & (shapely.intersects(candidates, frontage) if frontage is not None else False)
            & ~_any(candidates, competitors))
    ids, candidates = ids[keep], candidates[keep]
    submarkets = ids // 250
    groups, rows = _grouped(submarkets)
    return _out({"submarket": ([str(g) for g in groups], pa.string()),
                 "parcel_count": ([len(r) for r in rows], pa.int64()),
                 "geom": ([shapely.union_all(candidates[r]) for r in rows], "geometry")})


def habitat(paths, case):
    import shapely
    parcels, _ = _read(paths, "parcels")
    admin, _ = _read(paths, "admin_boundary")
    waterways, _ = _read(paths, "waterways")
    habitat_areas, _ = _read(paths, "habitat")
    protected, _ = _read(paths, "protected_areas")
    columns = {"reporting_region": ([], pa.string()), "parcel_count": ([], pa.int64()),
               "impacted_area": ([], pa.float64()), "geom": ([], "geometry")}
    mask = _union(admin.geometry.values)
    hit = shapely.intersects(parcels.geometry.values, mask)
    clipped = shapely.intersection(parcels.geometry.values[hit], mask)
    keep = _polygonal(clipped)
    ids, clipped = parcels.parcel_id.values[hit][keep], clipped[keep]
    riparian = _union(shapely.buffer(waterways.geometry.values, 35.0, quad_segs=8)) if len(waterways) else None
    if riparian is None:
        return _out(columns)
    hit = shapely.intersects(clipped, riparian)
    inside = shapely.intersection(clipped[hit], riparian)
    keep = _polygonal(inside)
    ids, inside = ids[hit][keep], inside[keep]
    keep = _any(inside, habitat_areas.geometry.values) & _any(inside, protected.geometry.values)
    ids, inside = ids[keep], inside[keep]
    regions, areas = ids % 7, shapely.area(inside)
    groups, rows = _grouped(regions)
    return _out({"reporting_region": ([str(g) for g in groups], pa.string()),
                 "parcel_count": ([len(r) for r in rows], pa.int64()),
                 "impacted_area": ([float(areas[r].sum()) for r in rows], pa.float64()),
                 "geom": ([shapely.union_all(inside[r]) for r in rows], "geometry")})


def emergency(paths, case):
    import shapely
    parcels, _ = _read(paths, "parcels")
    admin, _ = _read(paths, "admin_boundary")
    transit, _ = _read(paths, "transit")
    incidents, _ = _read(paths, "incidents")
    mask = _union(admin.geometry.values)
    hit = shapely.intersects(parcels.geometry.values, mask)
    blocks = shapely.intersection(parcels.geometry.values[hit], mask)
    keep = _polygonal(blocks)
    districts, blocks = parcels.parcel_id.values[hit][keep] % 9, blocks[keep]
    stations = transit.sort_values("station_id", kind="stable").geometry.values
    step = max(len(stations) // 48, 1)
    position = np.arange(len(stations))
    catchments = shapely.buffer(stations[(position % step == 0) & (position // step < 48)], 110.0, quad_segs=8)
    tree = shapely.STRtree(catchments)
    served = len(np.unique(tree.query(incidents.geometry.values, predicate="within")[0]))
    i, j = _pairs(blocks, catchments)
    coverage = _polygons(shapely.intersection(blocks[i], catchments[j]))
    keep = _nonempty(coverage)
    district, coverage = districts[i][keep], coverage[keep]
    areas = shapely.area(coverage)
    groups, rows = _grouped(district)
    return _out({"district": (groups, pa.int64()),
                 "covered_pairs": ([len(r) for r in rows], pa.int64()),
                 "covered_area": ([float(areas[r].sum()) for r in rows], pa.float64()),
                 "served_incidents": ([served] * len(groups), pa.int64()),
                 "geom": ([shapely.convex_hull(shapely.union_all(coverage[r])) for r in rows], "geometry")})


GEOPANDAS = {"parcel": parcel, "site": site, "flood": flood, "insurance": insurance, "zip": zip_counts,
             "network": network, "transit": transit, "corridor": corridor, "vegetation": vegetation,
             "retail": retail, "redevelopment": redevelopment, "habitat": habitat, "emergency": emergency}
