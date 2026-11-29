SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE b <> 0 ORDER BY b, id LIMIT 4
