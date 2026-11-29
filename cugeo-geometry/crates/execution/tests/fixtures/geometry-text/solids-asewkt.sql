SELECT s.id, ST_AsEWKT(ST_GeomFromWKB(s.geom), 2) FROM solids s
