CREATE TEMP VIEW parcel_bounds AS
SELECT ST_Envelope(ST_Collect(ST_GeomFromWKB(geometry, 0))) AS geom
FROM parcels WHERE geometry IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(geometry, 0));

CREATE TEMP VIEW parcel_study AS
SELECT ST_MakeEnvelope(
    ST_XMin(geom) + (ST_XMax(geom) - ST_XMin(geom)) * 0.2,
    ST_YMin(geom) + (ST_YMax(geom) - ST_YMin(geom)) * 0.2,
    ST_XMax(geom) - (ST_XMax(geom) - ST_XMin(geom)) * 0.2,
    ST_YMax(geom) - (ST_YMax(geom) - ST_YMin(geom)) * 0.2, 0) AS geom
FROM parcel_bounds;

CREATE TEMP VIEW parcel_clipped AS
SELECT parcel_id, ST_CollectionExtract(geom, 3) AS geom FROM (
    SELECT p.parcel_id, ST_Intersection(ST_GeomFromWKB(p.geometry, 0), s.geom) AS geom
    FROM parcels p CROSS JOIN parcel_study s
    WHERE p.geometry IS NOT NULL AND ST_Intersects(ST_GeomFromWKB(p.geometry, 0), s.geom)
) raw WHERE NOT ST_IsEmpty(ST_CollectionExtract(geom, 3));

CREATE TEMP VIEW parcel_join AS
SELECT c.parcel_id, z.zone_id, z.zone_type, c.geom
FROM parcel_clipped c JOIN zones z
  ON z.geometry IS NOT NULL AND ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0));

CREATE TEMP VIEW parcel_overlay AS
SELECT parcel_id, zone_id, zone_type, ST_CollectionExtract(geom, 3) AS geom FROM (
    SELECT c.parcel_id, z.zone_id, z.zone_type,
           ST_Intersection(c.geom, ST_GeomFromWKB(z.geometry, 0)) AS geom
    FROM parcel_clipped c JOIN zones z
      ON z.geometry IS NOT NULL AND ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0))
) raw WHERE NOT ST_IsEmpty(ST_CollectionExtract(geom, 3));
