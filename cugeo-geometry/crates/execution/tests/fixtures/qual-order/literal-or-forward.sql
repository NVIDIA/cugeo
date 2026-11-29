SELECT id, (1 / 0 > 0 OR id > 0) AS p, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
