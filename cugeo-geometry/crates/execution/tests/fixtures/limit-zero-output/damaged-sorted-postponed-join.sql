SELECT d.d_id, k.k_key, ST_X(ST_GeomFromWKB(d.d_geom)) AS x FROM damaged d JOIN keys k ON d.d_id = k.k_id ORDER BY d.d_id LIMIT 1
