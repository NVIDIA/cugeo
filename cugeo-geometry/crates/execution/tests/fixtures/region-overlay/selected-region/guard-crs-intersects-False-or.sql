SELECT a.id, a.k, a.id > 0 OR ST_Intersects(ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(c.g), 0.1)) FROM ra a JOIN crs c ON a.id = c.id
