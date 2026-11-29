SELECT id, id AS repeated, w, ST_GeomFromWKB(geom) AS geom, ST_Area(ST_GeomFromWKB(geom)) AS area FROM flat
