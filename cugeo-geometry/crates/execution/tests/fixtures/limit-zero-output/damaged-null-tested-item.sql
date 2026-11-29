SELECT d.d_id, CASE WHEN d.d_geom IS NULL THEN 1 ELSE 0 END AS n, CASE WHEN d.d_id <> 2 THEN COALESCE(ST_X(ST_GeomFromWKB(d.d_geom)), -1) ELSE -1 END AS x
FROM damaged d LIMIT 3
