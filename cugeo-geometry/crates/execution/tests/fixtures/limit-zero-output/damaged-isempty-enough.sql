SELECT d.d_id, CASE WHEN ST_IsEmpty(ST_GeomFromWKB(d.d_geom)) THEN 1 ELSE 0 END AS e
FROM damaged d LIMIT 1
