SELECT p.id, ST_AsText(ST_GeomFromWKB(p.geom)), ST_AsText(ST_GeomFromWKB(p.geom), 2), ST_AsEWKT(ST_GeomFromWKB(p.geom), 0) FROM points p
