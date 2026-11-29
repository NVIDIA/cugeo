SELECT id FROM bad WHERE ST_X(ST_GeomFromWKB(geom)) > 0 AND id <> 2
