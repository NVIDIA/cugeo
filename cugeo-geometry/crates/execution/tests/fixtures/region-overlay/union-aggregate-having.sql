SELECT a.k % 3 AS m, sum(a.id) AS s FROM ra a GROUP BY 1 HAVING ST_Area(ST_Union(ST_GeomFromWKB(a.g))) > 60
