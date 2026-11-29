SELECT p.p_id, ST_X(ST_GeomFromWKB(e.d_geom)) AS x FROM points p CROSS JOIN (SELECT m.d_geom FROM damaged m ORDER BY m.d_id LIMIT 1) e ORDER BY p.p_id LIMIT 3
