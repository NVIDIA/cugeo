CREATE TEMP VIEW emergency_admin_union AS
SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom
FROM admin_boundary;

CREATE TEMP VIEW emergency_clipped AS
SELECT p.parcel_id, ST_Intersection(ST_GeomFromWKB(p.geometry, 0), a.geom) AS geom
FROM parcels p CROSS JOIN emergency_admin_union a
WHERE ST_Intersects(ST_GeomFromWKB(p.geometry, 0), a.geom);

CREATE TEMP VIEW emergency_blocks AS
SELECT parcel_id, parcel_id % 9 AS district, geom
FROM emergency_clipped
WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon');

CREATE TEMP VIEW emergency_stations AS
SELECT station_id, geom
FROM (SELECT station_id, ST_GeomFromWKB(geometry, 0) AS geom,
             row_number() OVER (ORDER BY station_id) - 1 AS position,
             GREATEST(count(*) OVER () / 48, 1) AS step
      FROM transit) s
WHERE position % step = 0 AND position / step < 48;

CREATE TEMP VIEW emergency_catchments AS
SELECT station_id, ST_Buffer(geom, 110.0, 'quad_segs=8') AS geom
FROM emergency_stations;

CREATE TEMP VIEW emergency_served AS
SELECT i.incident_id, ST_GeomFromWKB(i.geometry, 0) AS geom
FROM incidents i
WHERE EXISTS (SELECT 1 FROM emergency_catchments c
              WHERE ST_Within(ST_GeomFromWKB(i.geometry, 0), c.geom));

CREATE TEMP VIEW emergency_coverage AS
SELECT b.parcel_id, b.district, c.station_id,
       ST_CollectionExtract(ST_Intersection(b.geom, c.geom), 3) AS geom
FROM emergency_blocks b JOIN emergency_catchments c ON ST_Intersects(b.geom, c.geom)
WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_Intersection(b.geom, c.geom), 3));

CREATE TEMP VIEW emergency_districts AS
SELECT district, count(*) AS covered_pairs, sum(ST_Area(geom)) AS covered_area,
       ST_ConvexHull(ST_Union(geom)) AS geom
FROM emergency_coverage
GROUP BY district;

CREATE TEMP VIEW emergency_final AS
SELECT d.district, d.covered_pairs, d.covered_area,
       (SELECT count(*) FROM emergency_served) AS served_incidents, d.geom
FROM emergency_districts d;
