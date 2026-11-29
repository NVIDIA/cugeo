SELECT ST_Area(ST_Union(ST_GeomFromWKB(a.g))) AS a FROM ra a
