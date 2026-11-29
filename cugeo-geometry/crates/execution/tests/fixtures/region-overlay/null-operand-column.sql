SELECT v.id, ST_Area(ST_Intersection(ST_GeomFromWKB(v.g), ST_GeomFromWKB(b.g))) AS a, ST_Difference(ST_GeomFromWKB(b.g), ST_GeomFromWKB(v.g)) AS g FROM voids v JOIN rb b ON b.id = v.id + 100
