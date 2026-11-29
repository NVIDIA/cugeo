SELECT d.d_id FROM damaged d WHERE NOT ST_IsEmpty(ST_GeomFromWKB(d.d_geom)) LIMIT 2
