SELECT d.d_id FROM damaged d WHERE ST_Intersects(ST_GeomFromWKB(d.d_geom), ST_MakeEnvelope(0, 0, 1, 1)) ORDER BY d.d_id LIMIT 1
