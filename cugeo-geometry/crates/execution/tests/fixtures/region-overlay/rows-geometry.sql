SELECT a.id, ST_GeomFromWKB(a.g) AS g FROM ra a WHERE a.k > 1
