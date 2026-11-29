SELECT p.p_id, ST_X(ST_GeomFromWKB(e.geometry)) AS x FROM points p CROSS JOIN (SELECT m.geometry FROM damaged_shp m ORDER BY m.d_id LIMIT 1) e ORDER BY p.p_id LIMIT 3
