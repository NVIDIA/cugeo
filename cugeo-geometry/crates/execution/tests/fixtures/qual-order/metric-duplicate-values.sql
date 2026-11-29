SELECT tag, ST_Distance(ST_GeomFromWKB(p), ST_GeomFromWKB(d)) < 4::float8 AS q FROM metric_rows
