SELECT id FROM nonnullable WHERE id = 2 AND ST_GeomFromWKB(geom) IS NULL
