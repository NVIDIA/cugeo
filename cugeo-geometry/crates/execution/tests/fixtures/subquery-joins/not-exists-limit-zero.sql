SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE NOT EXISTS (SELECT 1 FROM si i WHERE i.k = o.k LIMIT 0)
