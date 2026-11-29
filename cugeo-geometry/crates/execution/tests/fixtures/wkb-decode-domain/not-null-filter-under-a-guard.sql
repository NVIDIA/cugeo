SELECT id FROM bad WHERE geom IS NOT NULL AND (id = 2 OR ST_X(ST_GeomFromWKB(geom)) > 0)
