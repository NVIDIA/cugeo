SELECT id, t, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE id IN (1, 2) AND b <> 0 ORDER BY id
