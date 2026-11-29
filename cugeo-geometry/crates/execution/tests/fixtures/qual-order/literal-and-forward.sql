SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE 1 / 0 > 0 AND id < 0
