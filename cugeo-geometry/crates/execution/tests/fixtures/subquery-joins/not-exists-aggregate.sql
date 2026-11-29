SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE NOT EXISTS (SELECT max(i.kk) FROM si i WHERE i.id < 0)
