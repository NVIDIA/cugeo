SELECT d.d_id FROM damaged d WHERE d.d_geom IS NULL AND (d.d_id = 2 OR ST_X(ST_GeomFromWKB(d.d_geom)) > 100) LIMIT 1
