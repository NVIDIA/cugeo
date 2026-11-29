SELECT a.id, a.k, ST_Within(ST_GeomFromWKB(a.g), ST_Buffer(ST_GeomFromWKB(a.g), 1)) AS inside FROM ra a
