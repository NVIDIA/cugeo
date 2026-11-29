SELECT id, tag, (1::float8 / ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) > 0.1::float8 AND id > 0) AS q FROM metric_rows ORDER BY id LIMIT 1
