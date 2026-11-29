SELECT a.id, ST_Area(ST_Union(ST_GeomFromWKB(a.g)) OVER ()) AS a FROM ra a
