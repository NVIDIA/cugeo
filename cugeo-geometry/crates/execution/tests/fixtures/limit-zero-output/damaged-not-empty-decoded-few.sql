SELECT d.d_id FROM damaged d WHERE NOT ST_IsEmpty(ST_GeomFromWKB(d.d_geom)) AND (d.d_id = 2 OR ST_X(ST_GeomFromWKB(d.d_geom)) > 0) LIMIT 2
