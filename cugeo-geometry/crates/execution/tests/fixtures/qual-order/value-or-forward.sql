SELECT id, (a / b > 1 OR b = 0) AS p, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
