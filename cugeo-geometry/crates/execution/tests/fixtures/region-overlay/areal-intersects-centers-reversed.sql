SELECT p.id, r.id, p.k, r.k FROM parcels p JOIN centers r ON ST_Intersects(ST_Buffer(ST_GeomFromWKB(r.g), 0.5), ST_GeomFromWKB(p.g))
