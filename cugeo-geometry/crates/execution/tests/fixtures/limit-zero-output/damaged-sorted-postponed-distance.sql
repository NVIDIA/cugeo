SELECT d.d_id, ST_Distance(ST_GeomFromWKB(d.d_geom), ST_GeomFromWKB(d.d_geom)) AS v FROM damaged d ORDER BY d.d_id LIMIT 1
