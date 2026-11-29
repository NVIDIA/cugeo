SELECT id FROM iso WHERE ST_Intersects(ST_GeomFromWKB(geometry), ST_GeomFromText('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))'))
