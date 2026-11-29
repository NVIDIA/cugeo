SELECT a.id, ST_Area(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g), 0.5)) AS a FROM ra a JOIN rb b ON a.k = b.k
