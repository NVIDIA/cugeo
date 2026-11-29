SELECT a.id, ST_AsEWKT(ST_GeomFromWKB(b.geom)) FROM shapes a JOIN shapes b ON a.id = b.id + 2
