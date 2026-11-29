SELECT a.id, b.id, ST_Intersects(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g)), ST_GeomFromWKB(b.g)) AS hit FROM ra a JOIN ra b ON a.id = 4 AND b.id = 18
