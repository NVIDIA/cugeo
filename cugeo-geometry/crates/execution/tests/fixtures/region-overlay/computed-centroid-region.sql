SELECT p.id, r.id, p.k, r.k FROM ra p JOIN rb r ON ST_Intersects(ST_Centroid(ST_GeomFromWKB(p.g)), ST_Buffer(ST_GeomFromWKB(r.g), 0.5))
