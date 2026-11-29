SELECT a.id, b.id AS other, b.k FROM rr a JOIN rr b ON a.id <> b.id AND ST_DWithin(ST_GeomFromWKB(a.pt), ST_GeomFromWKB(b.pt), 1.5) WHERE a.k = 2 AND 2 = b.k
