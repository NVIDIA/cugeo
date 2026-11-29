SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE id < 0 AND 1 / 0 > 0
