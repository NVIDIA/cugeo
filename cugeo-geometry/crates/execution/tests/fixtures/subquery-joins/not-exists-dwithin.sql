SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE NOT EXISTS (SELECT 1 FROM si i WHERE ST_DWithin(ST_GeomFromWKB(i.g), ST_GeomFromWKB(o.g), 0.75))
