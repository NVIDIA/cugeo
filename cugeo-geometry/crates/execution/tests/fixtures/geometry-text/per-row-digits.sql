SELECT s.id, ST_AsText(ST_GeomFromWKB(s.geom), s.d) FROM shapes s
