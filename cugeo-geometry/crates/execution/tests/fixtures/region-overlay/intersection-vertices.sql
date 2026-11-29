SELECT a.id, b.id, ST_NPoints(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS n FROM ra a JOIN rb b ON a.k = b.k WHERE a.id NOT IN (10, 11)
