CREATE TEMP VIEW hcc_admin_union AS
SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom
FROM admin_boundary;

CREATE TEMP VIEW hcc_admin_clip AS
SELECT p.parcel_id, ST_Intersection(ST_GeomFromWKB(p.geometry, 0), a.geom) AS geom
FROM parcels p CROSS JOIN hcc_admin_union a
WHERE ST_Intersects(ST_GeomFromWKB(p.geometry, 0), a.geom);

CREATE TEMP VIEW hcc_admin_parcels AS
SELECT parcel_id, (parcel_id % 7)::text AS reporting_region, geom
FROM hcc_admin_clip
WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon');

CREATE TEMP VIEW hcc_waterway_buffers AS
SELECT waterway_id, ST_Buffer(ST_GeomFromWKB(geometry, 0), 35.0, 'quad_segs=8') AS geom
FROM waterways;

CREATE TEMP VIEW hcc_riparian AS
SELECT 0::bigint AS corridor_id, ST_Union(geom) AS geom
FROM hcc_waterway_buffers
GROUP BY corridor_id;

CREATE TEMP VIEW hcc_corridor_clip AS
SELECT p.parcel_id, p.reporting_region, ST_Intersection(p.geom, r.geom) AS geom
FROM hcc_admin_parcels p CROSS JOIN hcc_riparian r
WHERE ST_Intersects(p.geom, r.geom);

CREATE TEMP VIEW hcc_corridor_parcels AS
SELECT parcel_id, reporting_region, geom
FROM hcc_corridor_clip
WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon');

CREATE TEMP VIEW hcc_habitat_parcels AS
SELECT c.parcel_id, c.reporting_region, c.geom
FROM hcc_corridor_parcels c
WHERE EXISTS (SELECT 1 FROM habitat h
              WHERE ST_Intersects(c.geom, ST_GeomFromWKB(h.geometry, 0)));

CREATE TEMP VIEW hcc_impacted AS
SELECT h.parcel_id, h.reporting_region, ST_Area(h.geom) AS impacted_area, h.geom
FROM hcc_habitat_parcels h
WHERE EXISTS (SELECT 1 FROM protected_areas z
              WHERE ST_Intersects(h.geom, ST_GeomFromWKB(z.geometry, 0)));

CREATE TEMP VIEW hcc_summary AS
SELECT reporting_region, count(parcel_id) AS parcel_count,
       sum(impacted_area) AS impacted_area, ST_Union(geom) AS geom
FROM hcc_impacted
GROUP BY reporting_region;
