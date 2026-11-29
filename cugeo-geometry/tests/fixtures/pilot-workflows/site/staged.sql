CREATE TEMP VIEW site_bounds AS
SELECT count(*)::bigint AS parcel_count,
       ST_Envelope(ST_Collect(ST_GeomFromWKB(geometry, 0))) AS geom
FROM parcels
WHERE geometry IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(geometry, 0));

CREATE TEMP VIEW site_study AS
SELECT b.parcel_count, ST_MakeEnvelope(
    ST_XMin(b.geom) + (ST_XMax(b.geom) - ST_XMin(b.geom)) * 0.2,
    ST_YMin(b.geom) + (ST_YMax(b.geom) - ST_YMin(b.geom)) * 0.2,
    ST_XMax(b.geom) - (ST_XMax(b.geom) - ST_XMin(b.geom)) * 0.2,
    ST_YMax(b.geom) - (ST_YMax(b.geom) - ST_YMin(b.geom)) * 0.2, 0) AS geom
FROM site_bounds b;

CREATE TEMP VIEW site_clipped AS
SELECT p.parcel_id, ST_CollectionExtract(
    ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom), 3) AS geom
FROM parcels p CROSS JOIN site_study s
WHERE p.geometry IS NOT NULL
  AND ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom);

CREATE TEMP VIEW site_exclusion_inputs AS
SELECT exclusion_id, exclusion_type, ST_GeomFromWKB(geometry, 0) AS geom
FROM exclusion_zones WHERE geometry IS NOT NULL;

CREATE TEMP VIEW site_exclusion_union AS
SELECT count(*)::bigint AS exclusion_count, ST_Union(geom) AS geom
FROM site_exclusion_inputs;

CREATE TEMP VIEW site_suitable AS
SELECT c.parcel_id, ST_Difference(c.geom, e.geom) AS geom
FROM site_clipped c CROSS JOIN site_exclusion_union e;

CREATE TEMP VIEW site_station_buffers AS
SELECT station_id, ST_Buffer(ST_GeomFromWKB(geometry, 0), 200.0, 'quad_segs=8') AS geom
FROM transit WHERE geometry IS NOT NULL;

CREATE TEMP VIEW site_final AS
SELECT s.parcel_id, s.geom FROM site_suitable s
WHERE NOT ST_IsEmpty(s.geom)
  AND EXISTS (
      SELECT 1 FROM site_station_buffers t WHERE ST_Intersects(s.geom, t.geom)
  );
