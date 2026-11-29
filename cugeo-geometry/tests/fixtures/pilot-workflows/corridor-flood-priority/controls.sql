CREATE TEMP VIEW wrong_unfiltered_clip AS
SELECT geom FROM clipped_corridor;

CREATE TEMP VIEW wrong_unclipped_vegetation AS
SELECT v.veg_id, v.species,
       ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(v.geometry, 0), c.geom), 3) AS geom
FROM vegetation v JOIN corridor c
  ON ST_Intersects(ST_GeomFromWKB(v.geometry, 0), c.geom)
WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_Intersection(ST_GeomFromWKB(v.geometry, 0), c.geom), 3));

CREATE TEMP VIEW wrong_line_priority AS
SELECT v.veg_id, v.species, z.zone_id, ST_Intersection(v.geom, ST_GeomFromWKB(z.geometry, 0)) AS geom
FROM (SELECT v.veg_id, v.species, ST_Intersection(ST_GeomFromWKB(v.geometry, 0), c.geom) AS geom
      FROM vegetation v JOIN admin_corridor c
        ON ST_Intersects(ST_GeomFromWKB(v.geometry, 0), c.geom)) v
JOIN flood_zones z ON ST_Intersects(v.geom, ST_GeomFromWKB(z.geometry, 0));

CREATE TEMP VIEW wrong_pole_join AS
SELECT p.pole_id, p.pole_type, ST_GeomFromWKB(p.geometry, 0) AS geom
FROM poles p JOIN priority_buffers b ON ST_Intersects(ST_GeomFromWKB(p.geometry, 0), b.geom);
