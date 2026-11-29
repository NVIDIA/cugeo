SELECT r.id, a.id, r.k, a.k FROM centers r JOIN ra a ON r.id = a.id AND ST_Intersects(ST_Centroid(ST_Buffer(ST_GeomFromWKB(r.g), 0.5)), ST_GeomFromWKB(a.g))
