SELECT b.id, ST_Area(ST_Intersection(ST_GeomFromWKB(b.g), ST_GeomFromText('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))'))) AS a FROM bad b
