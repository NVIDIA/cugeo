SELECT a.id, b.id, ST_Contains(ST_GeomFromWKB(b.g), ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS inside FROM ra a JOIN ra b ON a.id = 4 AND b.id = 18
