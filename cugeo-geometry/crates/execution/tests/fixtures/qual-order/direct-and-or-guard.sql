SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE (b <> 0 AND a / b > 0) OR a IS NULL
