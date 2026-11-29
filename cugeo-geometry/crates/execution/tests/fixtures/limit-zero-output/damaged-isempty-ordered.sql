SELECT d.d_id FROM damaged d
WHERE d.d_id <> 2 AND NOT ST_IsEmpty(ST_GeomFromWKB(d.d_geom)) LIMIT 4
