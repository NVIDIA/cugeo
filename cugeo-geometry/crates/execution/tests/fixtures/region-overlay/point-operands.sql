SELECT p.id, ST_Area(ST_Intersection(ST_GeomFromWKB(p.g), ST_GeomFromWKB(b.g))) AS a FROM pts p JOIN rb b ON b.id = p.id + 100
