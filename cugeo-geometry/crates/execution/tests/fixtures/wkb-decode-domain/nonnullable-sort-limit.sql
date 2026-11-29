SELECT id, ST_GeomFromWKB(geom) FROM nonnullable ORDER BY id LIMIT 1
