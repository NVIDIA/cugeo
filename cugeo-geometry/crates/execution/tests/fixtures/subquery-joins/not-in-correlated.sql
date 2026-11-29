SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE o.k NOT IN (SELECT i.k FROM si i WHERE i.kk = o.v)
