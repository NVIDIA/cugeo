SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE (o.k, o.v) IN (SELECT i.k, i.kk FROM si i)
