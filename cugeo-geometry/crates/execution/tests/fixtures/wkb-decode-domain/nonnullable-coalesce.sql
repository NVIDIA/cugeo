SELECT id, COALESCE(CASE WHEN id = 2 THEN 0.0 ELSE ST_X(ST_GeomFromWKB(geom)) END, -1.0) FROM nonnullable
