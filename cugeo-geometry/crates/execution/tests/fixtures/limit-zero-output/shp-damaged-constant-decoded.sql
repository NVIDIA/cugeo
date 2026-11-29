SELECT p.p_id FROM points p CROSS JOIN (SELECT m.geometry FROM damaged_shp m WHERE m.d_id = 2 LIMIT 1) d WHERE p.p_id = 1 AND ST_GeomFromWKB(d.geometry) IS NOT NULL LIMIT 3
