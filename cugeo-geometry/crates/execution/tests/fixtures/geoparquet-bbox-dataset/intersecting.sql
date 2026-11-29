SELECT id, name FROM parts WHERE ST_Intersects(ST_GeomFromWKB(geom), ST_GeomFromText('POLYGON((-48 -30, 105 -30, 105 55, -48 55, -48 -30))'))
