SELECT d.d_id, COALESCE(ST_X(ST_GeomFromWKB(d.d_geom)), -1) AS x FROM damaged d ORDER BY d.d_id DESC LIMIT 2
