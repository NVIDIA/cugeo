SELECT a.id, m.id FROM ra a JOIN masks m ON ST_Intersects(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromText('POLYGON((2 2,5 2,5 5,2 5,2 2))')), ST_GeomFromWKB(m.g))
