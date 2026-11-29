SELECT a.id, m.id, ST_Intersects(ST_GeomFromWKB(a.g), ST_GeomFromWKB(m.g)) AS s, ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(m.g)) AS g FROM ra a CROSS JOIN masks m
