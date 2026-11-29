SELECT d.d_id, COALESCE(ST_X(ST_GeomFromWKB(d.geometry)), -1) AS x FROM damaged_shp d ORDER BY d.d_id DESC LIMIT 3
