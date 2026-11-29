CREATE TEMP VIEW vc_buffered AS
SELECT line_id, 0::bigint AS corridor_id,
       ST_Buffer(ST_GeomFromWKB(geometry, 0), 10.0, 'quad_segs=8') AS geom
FROM lines;
CREATE TEMP VIEW vc_dissolved AS
SELECT corridor_id, ST_Union(geom) AS geom FROM vc_buffered GROUP BY corridor_id;
CREATE TEMP VIEW vc_corridor AS
SELECT corridor_id, ST_MakeValid(geom) AS geom FROM vc_dissolved;
CREATE TEMP VIEW vc_vegetation AS
SELECT veg_id, veg_class, ST_MakeValid(ST_GeomFromWKB(geometry, 0)) AS geom
FROM vegetation;
CREATE TEMP VIEW vc_intersected AS
SELECT v.veg_id, v.veg_class,
       ST_CollectionExtract(ST_Intersection(v.geom, c.geom), 3) AS geom
FROM vc_vegetation v CROSS JOIN vc_corridor c
WHERE ST_Intersects(v.geom, c.geom);
CREATE TEMP VIEW vc_clipped AS
SELECT veg_id, veg_class, geom FROM vc_intersected WHERE NOT ST_IsEmpty(geom);
CREATE TEMP VIEW vc_centroid_buffers AS
SELECT veg_id, ST_Buffer(ST_Centroid(geom), 1.0, 'quad_segs=8') AS geom FROM vc_clipped;
CREATE TEMP VIEW vc_pole_join AS
SELECT p.pole_id, b.veg_id, ST_GeomFromWKB(p.geometry, 0) AS geom
FROM poles p JOIN vc_centroid_buffers b
ON ST_Within(ST_GeomFromWKB(p.geometry, 0), b.geom);
