SELECT id, ST_X(ST_GeomFromWKB(geom)) FROM bad WHERE geom IS NOT NULL
