SELECT a.id, a.k, ST_Intersects(ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(a.g), '-Infinity'::float8)) FROM ra a WHERE a.id = 1
