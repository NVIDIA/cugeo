SELECT id, ST_X(ST_GeomFromWKB(geom)) FROM bad WHERE id IN (1, 3) LIMIT 2
