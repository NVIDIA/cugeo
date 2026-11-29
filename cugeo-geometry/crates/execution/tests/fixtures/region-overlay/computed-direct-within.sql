SELECT a.id, b.id, m.id, ST_Within(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g)), ST_GeomFromWKB(m.g)) AS inside FROM ra a JOIN rb b ON a.k = b.k JOIN masks m ON m.id = a.k % 5 + 1
