SELECT a.id, a.k, ST_Intersects(ST_Buffer(ST_GeomFromWKB(c.g), 0.1), ST_GeomFromWKB(a.g)) FROM ra a JOIN crs c ON a.id = c.id WHERE a.id = 1
