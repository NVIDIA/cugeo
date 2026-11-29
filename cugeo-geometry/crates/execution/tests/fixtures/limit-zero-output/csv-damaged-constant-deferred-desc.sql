SELECT p.p_id, ST_X(ST_GeomFromWKB(d.geometry)) AS x FROM points p CROSS JOIN (SELECT m.geometry FROM damaged_csv m WHERE m.d_id = 2 LIMIT 1) d ORDER BY p.p_id DESC LIMIT 1
