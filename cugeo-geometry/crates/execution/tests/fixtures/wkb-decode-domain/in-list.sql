SELECT id, ST_Y(ST_GeomFromWKB(geom)) FROM bad WHERE id IN (1, 3, 4)
