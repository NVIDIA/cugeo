SELECT d.d_id FROM damaged d WHERE d.d_geom IS NOT NULL AND ST_X(ST_GeomFromWKB(d.d_geom)) > 0 LIMIT 2
