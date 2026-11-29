SELECT c.id FROM intersects_operands c WHERE ST_Intersects(COALESCE(ST_GeomFromWKB(c.g), ST_GeomFromText('POLYGON((2 -2,5 8,-3 2,7 2,-1 8,2 -2))')), ST_GeomFromText('POINT(2 3)'))
