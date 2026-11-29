SELECT a.id, ST_Intersects(ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(a.g), 0.1)) FROM ra a WHERE a.id < 0
