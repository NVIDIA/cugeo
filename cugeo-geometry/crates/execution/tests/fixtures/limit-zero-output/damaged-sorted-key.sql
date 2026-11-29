SELECT d.d_id FROM damaged d ORDER BY ST_X(ST_GeomFromWKB(d.d_geom)), d.d_id LIMIT 1
