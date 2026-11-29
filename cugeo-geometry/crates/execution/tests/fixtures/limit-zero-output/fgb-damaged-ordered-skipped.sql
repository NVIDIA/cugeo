SELECT d.d_id FROM damaged_fgb d
WHERE ST_Intersects(ST_GeomFromWKB(d.geometry), ST_MakeEnvelope(0, 0, 1, 1)) AND d.d_id <> 2 LIMIT 4
