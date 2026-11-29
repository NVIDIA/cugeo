SELECT d.d_id FROM damaged_csv d WHERE d.geometry IS NULL AND (d.d_id = 2 OR ST_X(ST_GeomFromWKB(d.geometry)) > 100) LIMIT 1
