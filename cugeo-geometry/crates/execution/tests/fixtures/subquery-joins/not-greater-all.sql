SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE NOT o.v > ALL (SELECT i.kk FROM si i WHERE i.k = o.k)
