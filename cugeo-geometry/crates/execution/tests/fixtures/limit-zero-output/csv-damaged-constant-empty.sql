SELECT p.p_id, ST_GeomFromWKB(d.geometry) AS g FROM points p CROSS JOIN (SELECT m.geometry FROM damaged_csv m WHERE m.d_id = 2 LIMIT 1) d WHERE p.p_id < 0 LIMIT 1
