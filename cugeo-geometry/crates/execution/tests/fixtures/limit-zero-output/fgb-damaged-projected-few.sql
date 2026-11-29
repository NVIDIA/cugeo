SELECT d.d_id, CASE WHEN ST_Intersects(ST_GeomFromWKB(d.geometry), ST_MakeEnvelope(0, 0, 1, 1)) THEN 1 ELSE 0 END AS v
FROM damaged_fgb d WHERE d.d_id <> 3 LIMIT 4
