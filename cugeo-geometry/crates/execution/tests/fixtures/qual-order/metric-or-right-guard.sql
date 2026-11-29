SELECT id, tag, (id IN (2, 8) OR 1::float8 / ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) > 0.1::float8) AS q FROM metric_rows ORDER BY id
