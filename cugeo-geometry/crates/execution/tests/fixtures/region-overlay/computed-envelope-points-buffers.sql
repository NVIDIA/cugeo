SELECT a.id, b.id, a.k, b.k FROM ra a JOIN rb b ON ST_Within(ST_Envelope(ST_Centroid(ST_GeomFromWKB(a.g))), ST_Buffer(ST_GeomFromWKB(b.g), 0.5))
