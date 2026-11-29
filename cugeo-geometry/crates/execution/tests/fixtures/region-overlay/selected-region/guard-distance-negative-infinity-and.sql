SELECT a.id, a.k, a.id < 0 AND ST_Intersects(ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(a.g), '-Infinity'::float8)) FROM ra a
