SELECT d.d_id, ST_Distance(ST_GeomFromWKB(d.geometry), ST_GeomFromWKB(d.geometry)) AS v FROM damaged_fgb d ORDER BY d.d_id LIMIT 1
