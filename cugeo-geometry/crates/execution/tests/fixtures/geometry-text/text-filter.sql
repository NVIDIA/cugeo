SELECT s.id FROM shapes s WHERE ST_AsText(ST_GeomFromWKB(s.geom)) = 'MULTIPOINT EMPTY' OR ST_AsText(ST_GeomFromWKB(s.geom), 0) = 'POINT(1 2)'
