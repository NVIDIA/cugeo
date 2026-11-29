SELECT id, tag, CASE WHEN id > 1 THEN ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) ELSE 99::float8 END AS q FROM metric_rows ORDER BY id
