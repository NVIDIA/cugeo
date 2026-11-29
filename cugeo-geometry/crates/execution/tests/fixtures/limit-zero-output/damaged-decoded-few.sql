SELECT d.d_id FROM damaged d
WHERE ST_GeomFromWKB(d.d_geom) IS NOT NULL AND d.d_id <> 3 LIMIT 4
