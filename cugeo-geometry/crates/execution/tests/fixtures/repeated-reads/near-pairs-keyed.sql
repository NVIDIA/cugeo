SELECT a.id, a.k, b.id AS other, b.k AS other_k FROM rr a JOIN rr b ON a.id <> b.id AND ST_DWithin(ST_GeomFromWKB(a.pt), ST_GeomFromWKB(b.pt), 1.5) WHERE 2 = a.k
