WITH network_buffers AS (
    SELECT segment_id, 0::bigint AS "group",
           ST_Buffer(ST_GeomFromWKB(geometry, 0), 18.0, 'quad_segs=8') AS geom
    FROM network
), corridor AS (
    SELECT ST_Union(geom) AS geom FROM network_buffers GROUP BY "group"
), admin_area AS (
    SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary
), clipped_corridor AS (
    SELECT ST_Intersection(c.geom, a.geom) AS geom
    FROM corridor c CROSS JOIN admin_area a
    WHERE ST_Intersects(c.geom, a.geom)
), admin_corridor AS (
    SELECT geom FROM clipped_corridor
    WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon')
), vegetation_in_corridor AS (
    SELECT v.veg_id, v.species,
           ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(v.geometry, 0), c.geom), 3) AS geom
    FROM vegetation v JOIN admin_corridor c
      ON ST_Intersects(ST_GeomFromWKB(v.geometry, 0), c.geom)
    WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(v.geometry, 0), c.geom), 3))
)
SELECT v.veg_id, v.species, z.zone_id,
       ST_CollectionExtract(ST_Intersection(v.geom, ST_GeomFromWKB(z.geometry, 0)), 3) AS geom
FROM vegetation_in_corridor v JOIN flood_zones z
  ON ST_Intersects(v.geom, ST_GeomFromWKB(z.geometry, 0))
WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_Intersection(v.geom, ST_GeomFromWKB(z.geometry, 0)), 3))
