SELECT id, CASE WHEN id > 100 THEN ST_DWithin(ST_GeomFromWKB(geom), ST_GeomFromText('POINT (2 1)'), -1.0) END AS w FROM plain ORDER BY id
