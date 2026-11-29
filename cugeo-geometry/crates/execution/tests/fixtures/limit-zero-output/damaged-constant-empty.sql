SELECT p.p_id, ST_GeomFromWKB(d.d_geom) AS g FROM points p CROSS JOIN (SELECT m.d_geom FROM damaged m WHERE m.d_id = 2 LIMIT 1) d WHERE p.p_id < 0 LIMIT 1
