SELECT count(geom), sum(CASE WHEN id = 2 THEN 0 ELSE ST_X(ST_GeomFromWKB(geom)) END) FROM bad
