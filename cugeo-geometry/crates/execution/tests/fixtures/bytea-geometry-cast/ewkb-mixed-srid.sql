SELECT id FROM ewkb WHERE ST_Intersects(geom, ST_MakeEnvelope(0, 0, 2, 2))
