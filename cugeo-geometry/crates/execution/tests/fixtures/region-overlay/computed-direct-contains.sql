SELECT a.id, b.id, m.id, ST_Contains(ST_GeomFromWKB(m.g), ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS inside FROM ra a JOIN rb b ON a.k = b.k JOIN masks m ON m.id = a.k % 5 + 1
