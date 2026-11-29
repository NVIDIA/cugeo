SELECT a.id, b.id AS other, b.label FROM rr a JOIN rr b ON a.id <> b.id AND ST_DWithin(ST_GeomFromWKB(a.pt), ST_GeomFromWKB(b.pt), 2.0) WHERE a.label = 'r2' AND b.label = 'r3'
