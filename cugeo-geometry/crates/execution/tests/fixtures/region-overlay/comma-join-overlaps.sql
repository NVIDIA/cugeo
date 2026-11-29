SELECT a.id, b.id, ST_Intersects(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g)) AS s, ST_Area(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS a FROM ra a, rb b
