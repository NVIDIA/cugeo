SELECT a.id, ST_NPoints(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS n FROM ra a JOIN rb b ON a.k = b.k
