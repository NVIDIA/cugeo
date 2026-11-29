SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) AS e FROM qa WHERE ST_XMin(ST_GeomFromWKB(qa.geom)) / b > 0 AND ST_X(ST_GeomFromWKB(qa.geom)) - 0.5 + (a - 2) * 2 + a + a > 5
