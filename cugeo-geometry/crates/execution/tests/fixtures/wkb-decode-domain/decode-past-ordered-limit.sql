SELECT id, ST_X(ST_GeomFromWKB(geom)) FROM bad ORDER BY id LIMIT 1
