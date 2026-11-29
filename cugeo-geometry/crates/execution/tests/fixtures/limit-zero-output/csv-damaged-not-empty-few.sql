SELECT d.d_id FROM damaged_csv d WHERE NOT ST_IsEmpty(ST_GeomFromWKB(d.geometry)) LIMIT 3
