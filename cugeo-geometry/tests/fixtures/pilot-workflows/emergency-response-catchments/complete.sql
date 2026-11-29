WITH admin_union AS (
    SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary
), clipped AS (
    SELECT p.parcel_id, ST_Intersection(ST_GeomFromWKB(p.geometry, 0), a.geom) AS geom
    FROM parcels p CROSS JOIN admin_union a
    WHERE ST_Intersects(ST_GeomFromWKB(p.geometry, 0), a.geom)
), blocks AS (
    SELECT parcel_id, parcel_id % 9 AS district, geom FROM clipped
    WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon')
), stations AS (
    SELECT station_id, geom
    FROM (SELECT station_id, ST_GeomFromWKB(geometry, 0) AS geom,
                 row_number() OVER (ORDER BY station_id) - 1 AS position,
                 GREATEST(count(*) OVER () / 48, 1) AS step
          FROM transit) s
    WHERE position % step = 0 AND position / step < 48
), catchments AS (
    SELECT station_id, ST_Buffer(geom, 110.0, 'quad_segs=8') AS geom FROM stations
), served AS (
    SELECT i.incident_id FROM incidents i
    WHERE EXISTS (SELECT 1 FROM catchments c
                  WHERE ST_Within(ST_GeomFromWKB(i.geometry, 0), c.geom))
), coverage AS (
    SELECT b.district, ST_CollectionExtract(ST_Intersection(b.geom, c.geom), 3) AS geom
    FROM blocks b JOIN catchments c ON ST_Intersects(b.geom, c.geom)
)
SELECT district, count(*) AS covered_pairs, sum(ST_Area(geom)) AS covered_area,
       (SELECT count(*) FROM served) AS served_incidents,
       ST_ConvexHull(ST_Union(geom)) AS geom
FROM coverage
WHERE NOT ST_IsEmpty(geom)
GROUP BY district;
