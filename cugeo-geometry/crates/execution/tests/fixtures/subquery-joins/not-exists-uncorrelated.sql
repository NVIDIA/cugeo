SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE o.v > 5 AND NOT EXISTS (SELECT 1 FROM si i WHERE i.kk > 100)
