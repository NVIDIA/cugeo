CREATE TEMP VIEW redevelopment_bounds AS
SELECT count(*)::bigint AS parcel_count, ST_Envelope(ST_Collect(ST_GeomFromWKB(geometry, 0))) AS geom
FROM parcels
WHERE geometry IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(geometry, 0));

CREATE TEMP VIEW redevelopment_study AS
SELECT b.parcel_count, ST_MakeEnvelope(
    ST_XMin(b.geom) + (ST_XMax(b.geom) - ST_XMin(b.geom)) * 0.15,
    ST_YMin(b.geom) + (ST_YMax(b.geom) - ST_YMin(b.geom)) * 0.15,
    ST_XMax(b.geom) - (ST_XMax(b.geom) - ST_XMin(b.geom)) * 0.15,
    ST_YMax(b.geom) - (ST_YMax(b.geom) - ST_YMin(b.geom)) * 0.15, 0) AS geom
FROM redevelopment_bounds b;

CREATE TEMP VIEW redevelopment_clipped AS
SELECT p.parcel_id, ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom), 3) AS geom
FROM parcels p CROSS JOIN redevelopment_study s
WHERE p.geometry IS NOT NULL AND ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom);

CREATE TEMP VIEW redevelopment_exclusion_inputs AS
SELECT exclusion_id, exclusion_type, ST_GeomFromWKB(geometry, 0) AS geom
FROM exclusion_zones
WHERE geometry IS NOT NULL;

CREATE TEMP VIEW redevelopment_exclusion_union AS
SELECT count(*)::bigint AS exclusion_count, ST_Union(geom) AS geom
FROM redevelopment_exclusion_inputs;

CREATE TEMP VIEW redevelopment_developable AS
SELECT c.parcel_id, ST_Difference(c.geom, e.geom) AS geom
FROM redevelopment_clipped c CROSS JOIN redevelopment_exclusion_union e;

CREATE TEMP VIEW redevelopment_station_buffers AS
SELECT station_id, ST_Buffer(ST_GeomFromWKB(geometry, 0), 150.0, 'quad_segs=8') AS geom
FROM transit
WHERE geometry IS NOT NULL;

CREATE TEMP VIEW redevelopment_candidates AS
SELECT d.parcel_id, d.geom
FROM redevelopment_developable d
WHERE NOT ST_IsEmpty(d.geom) AND EXISTS (
    SELECT 1 FROM redevelopment_station_buffers t WHERE ST_Intersects(d.geom, t.geom)
);

CREATE TEMP VIEW redevelopment_fragments AS
SELECT c.parcel_id, z.zone_id, z.zone_type,
       ST_CollectionExtract(ST_Intersection(c.geom, ST_GeomFromWKB(z.geometry, 0)), 3) AS geom
FROM redevelopment_candidates c JOIN zones z
  ON z.geometry IS NOT NULL AND ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0));

CREATE TEMP VIEW redevelopment_final AS
SELECT zone_type::text AS zone_group, zone_type, ST_Union(geom) AS geom
FROM redevelopment_fragments
WHERE NOT ST_IsEmpty(geom)
GROUP BY zone_type;
