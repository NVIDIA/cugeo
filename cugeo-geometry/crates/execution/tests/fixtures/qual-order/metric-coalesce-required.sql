SELECT id, COALESCE(CASE WHEN id > 1 THEN 1::float8 / ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) END, 99::float8) AS q FROM metric_rows ORDER BY id
