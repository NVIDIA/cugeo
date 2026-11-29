SELECT a.id, a.k, ST_Contains(ST_Buffer(ST_GeomFromWKB(a.g), 1e125), ST_GeomFromWKB(a.g)) FROM ra a WHERE a.id = 1
