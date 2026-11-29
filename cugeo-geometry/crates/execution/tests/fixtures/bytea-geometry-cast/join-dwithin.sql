SELECT a.id, b.id FROM shapes a JOIN shapes b ON ST_DWithin(ST_GeomFromWKB(a.geom), b.geom, 1.0)
