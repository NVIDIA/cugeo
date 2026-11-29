SELECT a.id, ST_Union(ST_GeomFromWKB(a.g)) AS g FROM ra a GROUP BY a.id
