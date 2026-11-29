SELECT id, tag, CASE WHEN id NOT IN (2, 8) THEN (1::float8 / ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) > 0.1::float8 AND id > 0) ELSE false END AS q FROM metric_rows ORDER BY id
