WITH
admin_mask AS (
    SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom
    FROM admin_boundary WHERE geometry IS NOT NULL
),
buildings_in_admin AS (
    SELECT b.building_id,
           ST_Intersection(ST_GeomFromWKB(b.geometry, 0), a.geom) AS geom
    FROM buildings b CROSS JOIN admin_mask a
    WHERE b.geometry IS NOT NULL
      AND ST_Intersects(ST_GeomFromWKB(b.geometry, 0), a.geom)
),
clipped AS (
    SELECT building_id, geom FROM buildings_in_admin WHERE NOT ST_IsEmpty(geom)
),
station_buffers AS (
    SELECT t.station_id,
           ST_Buffer(ST_GeomFromWKB(t.geometry, 0), 125.0::double precision, 'quad_segs=8') AS geom
    FROM transit t WHERE t.geometry IS NOT NULL
),
unserved AS (
    SELECT b.building_id, b.geom
    FROM clipped b
    WHERE NOT EXISTS (
        SELECT 1 FROM station_buffers t WHERE ST_Intersects(b.geom, t.geom)
    )
),
gap_buffers AS (
    SELECT building_id, ST_Buffer(ST_Centroid(geom), 35.0::double precision, 'quad_segs=8') AS geom
    FROM unserved
),
parcel_associations_raw AS (
    SELECT g.building_id, p.parcel_id,
           ST_Intersection(g.geom, ST_GeomFromWKB(p.geometry, 0)) AS geom
    FROM gap_buffers g JOIN parcels p
      ON p.geometry IS NOT NULL
     AND ST_Intersects(g.geom, ST_GeomFromWKB(p.geometry, 0))
),
parcel_associations AS (
    SELECT building_id, parcel_id, geom FROM parcel_associations_raw
    WHERE NOT ST_IsEmpty(geom) AND GeometryType(geom) IN ('POLYGON', 'MULTIPOLYGON')
)
SELECT parcel_id, geom FROM parcel_associations
