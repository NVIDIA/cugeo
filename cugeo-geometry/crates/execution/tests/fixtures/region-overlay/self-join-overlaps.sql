SELECT a.id, b.id, ST_Area(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS o FROM ra a JOIN ra b ON a.id < b.id AND ST_Intersects(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))
