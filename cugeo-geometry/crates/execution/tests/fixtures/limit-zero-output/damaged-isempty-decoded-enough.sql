SELECT d.d_id, CASE WHEN ST_IsEmpty(ST_GeomFromWKB(d.d_geom)) THEN 1 ELSE 0 END AS e, CASE WHEN d.d_id = 1 THEN ST_X(ST_GeomFromWKB(d.d_geom)) ELSE -1 END AS x
FROM damaged d LIMIT 1
