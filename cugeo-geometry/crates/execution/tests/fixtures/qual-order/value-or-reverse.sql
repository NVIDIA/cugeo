SELECT id, (b = 0 OR a / b > 1) AS p, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
