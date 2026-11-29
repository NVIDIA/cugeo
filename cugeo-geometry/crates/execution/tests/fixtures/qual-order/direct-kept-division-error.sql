SELECT id, a / b, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE id = 2
