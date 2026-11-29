SELECT id, (b <> 0 AND a / b > 1) AS p, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
