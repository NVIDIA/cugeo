SELECT a.id, b.id, a.k, b.k, ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(b.g), 0.5) FROM ra a JOIN rb b ON ST_Intersects(ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(b.g), 0.5))
