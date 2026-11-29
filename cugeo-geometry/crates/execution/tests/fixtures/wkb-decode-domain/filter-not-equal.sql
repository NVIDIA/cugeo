SELECT id, ST_X(ST_GeomFromWKB(geom)) FROM bad WHERE id <> 2
