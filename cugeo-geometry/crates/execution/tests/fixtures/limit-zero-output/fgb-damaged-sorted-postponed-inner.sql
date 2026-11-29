SELECT * FROM (SELECT d.d_id, ST_X(ST_GeomFromWKB(d.geometry)) AS x FROM damaged_fgb d ORDER BY d.d_id LIMIT 3) s LIMIT 1
