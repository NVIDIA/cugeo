SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE EXISTS (SELECT i.id FROM si i WHERE o.k = i.k AND i.kk > o.v)
