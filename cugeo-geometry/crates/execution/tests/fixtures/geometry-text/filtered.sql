SELECT s.id, ST_AsText(ST_GeomFromWKB(s.geom), 1) FROM shapes s WHERE s.id % 3 = 0
