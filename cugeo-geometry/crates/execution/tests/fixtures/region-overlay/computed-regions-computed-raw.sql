SELECT a.id, b.id, a.k, b.k, ST_Buffer(ST_GeomFromWKB(a.g), 0.25), ST_GeomFromWKB(b.g) FROM ra a JOIN rb b ON ST_Intersects(ST_Buffer(ST_GeomFromWKB(a.g), 0.25), ST_GeomFromWKB(b.g))
