SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE i.k = o.k AND NOT EXISTS (SELECT 1 FROM sr r WHERE r.k = i.k))
