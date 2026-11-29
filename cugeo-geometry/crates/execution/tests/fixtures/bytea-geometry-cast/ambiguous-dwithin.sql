SELECT ST_DWithin(a.geom, b.geom, 1.0) FROM shapes a, shapes b
