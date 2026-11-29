SELECT a.id, ST_Area(ST_GeomFromWKB(a.g)) AS a, ST_NPoints(ST_GeomFromWKB(a.g)) AS n, ST_IsEmpty(ST_GeomFromWKB(a.g)) AS e FROM ra a
