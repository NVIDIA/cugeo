SELECT id, ST_GeomFromWKB(geom) FROM nonnullable WHERE ST_X(ST_GeomFromWKB(geom)) > 0 AND 1 / (id - 2) > 0 AND id <> 2
