CREATE TEMP VIEW transit_admin_source AS
SELECT admin_id, ST_GeomFromWKB(geometry, 0) AS geom FROM admin_boundary;

CREATE TEMP VIEW transit_building_source AS
SELECT building_id, ST_GeomFromWKB(geometry, 0) AS geom FROM buildings;

CREATE TEMP VIEW transit_parcel_source AS
SELECT parcel_id, ST_GeomFromWKB(geometry, 0) AS geom FROM parcels;

CREATE TEMP VIEW transit_station_source AS
SELECT station_id, ST_GeomFromWKB(geometry, 0) AS geom FROM transit;

CREATE TEMP VIEW transit_admin_mask AS
SELECT COUNT(*)::bigint AS admin_count, ST_Union(geom) AS geom
FROM transit_admin_source WHERE geom IS NOT NULL;

CREATE TEMP VIEW transit_clip_raw AS
SELECT b.building_id,
       ST_Intersection(b.geom, a.geom) AS geom
FROM transit_building_source b CROSS JOIN transit_admin_mask a
WHERE b.geom IS NOT NULL
  AND ST_Intersects(b.geom, a.geom);

CREATE TEMP VIEW transit_clipped AS
SELECT building_id, geom FROM transit_clip_raw WHERE NOT ST_IsEmpty(geom);

CREATE TEMP VIEW transit_station_buffers AS
SELECT t.station_id,
       ST_Buffer(t.geom, 125.0::double precision, 'quad_segs=8') AS geom
FROM transit_station_source t WHERE t.geom IS NOT NULL;

CREATE TEMP VIEW transit_served AS
SELECT b.building_id, t.station_id, b.geom
FROM transit_clipped b JOIN transit_station_buffers t
  ON ST_Intersects(b.geom, t.geom);

CREATE TEMP VIEW transit_unserved AS
SELECT b.building_id, b.geom FROM transit_clipped b
WHERE NOT EXISTS (
    SELECT 1 FROM transit_station_buffers t WHERE ST_Intersects(b.geom, t.geom)
);

CREATE TEMP VIEW transit_centroids AS
SELECT building_id, ST_Centroid(geom) AS geom FROM transit_unserved;

CREATE TEMP VIEW transit_gap_buffers AS
SELECT building_id, ST_Buffer(geom, 35.0::double precision, 'quad_segs=8') AS geom
FROM transit_centroids;

CREATE TEMP VIEW transit_parcel_associations_raw AS
SELECT g.building_id, p.parcel_id,
       ST_Intersection(g.geom, p.geom) AS geom
FROM transit_gap_buffers g JOIN transit_parcel_source p
  ON p.geom IS NOT NULL
 AND ST_Intersects(g.geom, p.geom);

CREATE TEMP VIEW transit_parcel_associations AS
SELECT building_id, parcel_id, geom FROM transit_parcel_associations_raw
WHERE NOT ST_IsEmpty(geom) AND GeometryType(geom) IN ('POLYGON', 'MULTIPOLYGON');

CREATE TEMP VIEW transit_final AS
SELECT parcel_id, geom FROM transit_parcel_associations;

CREATE TEMP VIEW transit_wrong_unserved AS
SELECT building_id, station_id, geom FROM transit_served;

CREATE TEMP VIEW transit_wrong_centroids AS
SELECT building_id, station_id, ST_Centroid(geom) AS geom FROM transit_wrong_unserved;

CREATE TEMP VIEW transit_wrong_gap_buffers AS
SELECT building_id, station_id,
       ST_Buffer(geom, 35.0::double precision, 'quad_segs=8') AS geom
FROM transit_wrong_centroids;

CREATE TEMP VIEW transit_wrong_parcel_associations_raw AS
SELECT g.building_id, g.station_id, p.parcel_id,
       ST_Intersection(g.geom, p.geom) AS geom
FROM transit_wrong_gap_buffers g JOIN transit_parcel_source p
  ON p.geom IS NOT NULL
 AND ST_Intersects(g.geom, p.geom);

CREATE TEMP VIEW transit_wrong_parcel_associations AS
SELECT building_id, station_id, parcel_id, geom
FROM transit_wrong_parcel_associations_raw
WHERE NOT ST_IsEmpty(geom) AND GeometryType(geom) IN ('POLYGON', 'MULTIPOLYGON');

CREATE TEMP VIEW transit_wrong_final AS
SELECT parcel_id, geom FROM transit_wrong_parcel_associations;
