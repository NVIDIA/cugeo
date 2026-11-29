SELECT a.id, c.id, ST_Area(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(c.g))) AS a FROM bad a JOIN bad c ON a.id < c.id AND ST_Intersects(ST_GeomFromWKB(a.g), ST_GeomFromWKB(c.g))
