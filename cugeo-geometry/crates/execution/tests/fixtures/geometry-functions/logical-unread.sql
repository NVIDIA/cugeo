SELECT id, id AS repeated, w FROM (SELECT id, w, ST_GeomFromWKB(geom) AS geom FROM flat) q
