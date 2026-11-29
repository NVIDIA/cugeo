SELECT id, CASE WHEN id < 3 THEN ST_GeomFromText('POINT(9 9)') ELSE ST_GeomFromWKB(geometry) END AS g FROM iso
