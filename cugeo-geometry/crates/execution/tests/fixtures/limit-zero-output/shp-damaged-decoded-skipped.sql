SELECT d.d_id FROM damaged_shp d
WHERE ST_GeomFromWKB(d.geometry) IS NOT NULL AND d.d_id <> 2 LIMIT 4
