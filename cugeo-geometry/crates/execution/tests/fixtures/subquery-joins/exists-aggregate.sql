SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE EXISTS (SELECT count(*) FROM si i WHERE i.id < 0)
