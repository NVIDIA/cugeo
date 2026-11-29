SELECT b.id, ST_Union(ST_GeomFromWKB(b.g), ST_GeomFromText('POLYGON((0 0, 4 0, 4 4, 0 4, 0 0))')) AS u FROM bad b
