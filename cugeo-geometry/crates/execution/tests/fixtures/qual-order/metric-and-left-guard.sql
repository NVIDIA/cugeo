SELECT id, tag, (1::float8 / ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) > 0.1::float8 AND id NOT IN (2, 8)) AS q FROM metric_rows ORDER BY id
