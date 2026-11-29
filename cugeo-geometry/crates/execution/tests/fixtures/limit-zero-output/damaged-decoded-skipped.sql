SELECT d.d_id FROM damaged d
WHERE ST_GeomFromWKB(d.d_geom) IS NOT NULL AND d.d_id <> 2 LIMIT 4
