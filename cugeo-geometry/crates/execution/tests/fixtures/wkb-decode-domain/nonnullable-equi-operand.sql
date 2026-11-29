SELECT id, ST_GeomFromWKB(geom) FROM nonnullable JOIN keys ON id = k
