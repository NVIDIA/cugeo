SELECT id, 1 / 0 AS v, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa LIMIT 0
