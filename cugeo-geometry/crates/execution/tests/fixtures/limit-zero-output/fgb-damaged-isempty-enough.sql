SELECT d.d_id, CASE WHEN ST_IsEmpty(ST_GeomFromWKB(d.geometry)) THEN 1 ELSE 0 END AS e
FROM damaged_fgb d LIMIT 1
