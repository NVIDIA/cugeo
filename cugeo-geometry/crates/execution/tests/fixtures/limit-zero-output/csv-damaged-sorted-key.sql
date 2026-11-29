SELECT d.d_id FROM damaged_csv d ORDER BY ST_X(ST_GeomFromWKB(d.geometry)), d.d_id LIMIT 1
