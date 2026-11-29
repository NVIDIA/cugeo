SELECT c.id FROM collapsed c WHERE ST_Intersects(ST_MakeValid(ST_GeomFromWKB(c.g)), ST_GeomFromText('POLYGON((2 -2,5 8,-3 2,7 2,-1 8,2 -2))'))
