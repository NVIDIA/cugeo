SELECT a.k % 4 AS m, ST_Union(ST_GeomFromWKB(a.g)) AS g FROM ra a GROUP BY 1
