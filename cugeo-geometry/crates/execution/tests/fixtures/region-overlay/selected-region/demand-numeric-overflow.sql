SELECT a.id, a.k, ST_Intersects(ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(a.g), 1e308 * (SELECT max(id)::float8 FROM ra))) FROM ra a WHERE a.id = 1
