SELECT p.id, ST_IsEmpty(ST_GeomFromWKB(p.pt)) AS e FROM rr p WHERE EXISTS (SELECT 1 FROM rr q WHERE q.k = p.k AND q.id <> p.id)
