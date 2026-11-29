SELECT b.id, ST_Area(ST_Union(ST_GeomFromWKB(b.g), ST_GeomFromText('POLYGON((1 1, 3 1, 3 3, 1 3, 1 1))'))) AS a FROM bad b WHERE b.id = 4
