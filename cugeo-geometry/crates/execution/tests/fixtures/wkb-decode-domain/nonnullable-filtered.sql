SELECT id, ST_GeomFromWKB(geom) FROM nonnullable WHERE id <> 2
