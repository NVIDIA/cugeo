SELECT a.k, ST_Union(ST_GeomFromWKB(b.g)) AS g FROM ra a JOIN rb b ON a.k = b.k GROUP BY a.k
