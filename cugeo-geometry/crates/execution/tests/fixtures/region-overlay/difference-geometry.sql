SELECT a.id, b.id, ST_Difference(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g)) AS g FROM ra a JOIN rb b ON a.k = b.k
