SELECT id, dt + 2147483000, ST_X(ST_GeomFromWKB(geom)) FROM tt
