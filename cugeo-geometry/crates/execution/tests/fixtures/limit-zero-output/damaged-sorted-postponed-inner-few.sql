SELECT * FROM (SELECT d.d_id, ST_X(ST_GeomFromWKB(d.d_geom)) AS x FROM damaged d ORDER BY d.d_id LIMIT 3) s LIMIT 2
