SELECT c.id, ST_GeometryType(CASE WHEN c.id = 1 THEN ST_GeomFromText('POLYGON((2 -2,5 8,-3 2,7 2,-1 8,2 -2))') ELSE ST_GeomFromWKB(c.g) END) FROM declared_intersects_operands c
