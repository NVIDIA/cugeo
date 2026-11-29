SELECT d.d_id FROM damaged_csv d
WHERE ST_GeomFromWKB(d.geometry) IS NOT NULL AND d.d_id <> 3 LIMIT 4
