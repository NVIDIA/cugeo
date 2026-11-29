CREATE TEMP VIEW network_buffers AS
SELECT segment_id, 0::bigint AS "group",
       ST_Buffer(ST_GeomFromWKB(geometry, 0), 18.0, 'quad_segs=8') AS geom
FROM network;

CREATE TEMP VIEW corridor AS
SELECT ST_Union(geom) AS geom FROM network_buffers GROUP BY "group";

CREATE TEMP VIEW admin_area AS
SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary;

CREATE TEMP VIEW clipped_corridor AS
SELECT ST_Intersection(c.geom, a.geom) AS geom
FROM corridor c CROSS JOIN admin_area a
WHERE ST_Intersects(c.geom, a.geom);

CREATE TEMP VIEW admin_corridor AS
SELECT geom FROM clipped_corridor
WHERE ST_GeometryType(geom) IN ('ST_Polygon', 'ST_MultiPolygon');

CREATE TEMP VIEW vegetation_in_corridor AS
SELECT v.veg_id, v.species,
       ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(v.geometry, 0), c.geom), 3) AS geom
FROM vegetation v JOIN admin_corridor c
  ON ST_Intersects(ST_GeomFromWKB(v.geometry, 0), c.geom)
WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(v.geometry, 0), c.geom), 3));

CREATE TEMP VIEW priority AS
SELECT v.veg_id, v.species, z.zone_id,
       ST_CollectionExtract(ST_Intersection(v.geom, ST_GeomFromWKB(z.geometry, 0)), 3) AS geom
FROM vegetation_in_corridor v JOIN flood_zones z
  ON ST_Intersects(v.geom, ST_GeomFromWKB(z.geometry, 0))
WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_Intersection(v.geom, ST_GeomFromWKB(z.geometry, 0)), 3));

CREATE TEMP VIEW priority_buffers AS
SELECT veg_id, species, zone_id, ST_Buffer(geom, 12.0, 'quad_segs=8') AS geom
FROM priority;

CREATE TEMP VIEW near_priority_poles AS
SELECT p.pole_id, p.pole_type, ST_GeomFromWKB(p.geometry, 0) AS geom
FROM poles p
WHERE EXISTS (
    SELECT 1 FROM priority_buffers b
    WHERE ST_Intersects(ST_GeomFromWKB(p.geometry, 0), b.geom)
);
