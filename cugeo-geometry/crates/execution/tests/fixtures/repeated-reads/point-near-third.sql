SELECT p.id, p.label FROM rr p WHERE ST_DWithin(ST_GeomFromWKB(p.pt), (SELECT ST_GeomFromWKB(q.pt) FROM rr q WHERE q.id = 3), 1.0)
