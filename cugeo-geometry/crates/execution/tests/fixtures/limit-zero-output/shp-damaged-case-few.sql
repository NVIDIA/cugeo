SELECT d.d_id, CASE WHEN d.d_id = 3 THEN 0 WHEN ST_Intersects(ST_GeomFromWKB(d.geometry), ST_MakeEnvelope(0, 0, 1, 1)) THEN 1 ELSE 2 END AS v
FROM damaged_shp d LIMIT 4
