SELECT id, ST_Y(ST_GeomFromWKB(geom)) FROM bad WHERE id <> 2 AND ST_X(ST_GeomFromWKB(geom)) > 1
