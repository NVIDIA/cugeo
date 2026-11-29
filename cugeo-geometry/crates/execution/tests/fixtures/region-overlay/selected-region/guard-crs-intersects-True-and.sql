SELECT a.id, a.k, a.id < 0 AND ST_Intersects(ST_Buffer(ST_GeomFromWKB(c.g), 0.1), ST_GeomFromWKB(a.g)) FROM ra a JOIN crs c ON a.id = c.id
