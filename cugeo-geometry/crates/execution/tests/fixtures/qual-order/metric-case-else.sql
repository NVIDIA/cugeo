SELECT id, tag, CASE WHEN id = 1 THEN 99::float8 ELSE ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) END AS q FROM metric_rows ORDER BY id
