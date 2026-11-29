SELECT id, CASE WHEN id = 2 THEN ST_GeomFromText('POINT(9 9)') ELSE ST_GeomFromWKB(geom) END FROM nonnullable
