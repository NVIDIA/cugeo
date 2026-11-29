SELECT s.id, ST_AsText(ST_GeomFromWKB(s.geom), NULL), ST_AsEWKT(ST_GeomFromWKB(s.geom), NULL) FROM shapes s
