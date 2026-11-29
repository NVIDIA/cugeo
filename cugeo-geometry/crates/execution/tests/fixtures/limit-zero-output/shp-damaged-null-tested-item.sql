SELECT d.d_id, CASE WHEN d.geometry IS NULL THEN 1 ELSE 0 END AS n, CASE WHEN d.d_id <> 2 THEN COALESCE(ST_X(ST_GeomFromWKB(d.geometry)), -1) ELSE -1 END AS x
FROM damaged_shp d LIMIT 3
