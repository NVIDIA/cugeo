SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE o.v > 7 OR NOT EXISTS (SELECT 1 FROM sr r WHERE r.id = 201)
