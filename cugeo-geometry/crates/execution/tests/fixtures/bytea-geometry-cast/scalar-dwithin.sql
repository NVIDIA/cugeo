SELECT id, ST_DWithin(geom, ST_MakePoint(5, 5), 1.5) FROM shapes
