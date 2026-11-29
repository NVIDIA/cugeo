SELECT a.id, ST_Area(ST_GeomFromWKB(a.g)) AS s FROM ra a ORDER BY s DESC NULLS LAST, a.id LIMIT 6
