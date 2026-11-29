SELECT a.id, b.id, ST_Area(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS a, ST_IsEmpty(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS e FROM ra a JOIN rb b ON a.k = b.k
