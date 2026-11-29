SELECT s.id, ST_AsEWKT(ST_GeomFromWKB(s.geom)), ST_AsEWKT(ST_GeomFromWKB(s.geom), 2) FROM shapes s
