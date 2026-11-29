SELECT a.k % 3 AS m, count(*) AS c, ST_Area(ST_Union(ST_GeomFromWKB(a.g))) AS a, ST_NPoints(ST_Union(ST_GeomFromWKB(a.g))) AS n, ST_IsEmpty(ST_Union(ST_GeomFromWKB(a.g))) AS e FROM ra a GROUP BY 1
