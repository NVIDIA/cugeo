SELECT id, ST_GeomFromWKB(geometry) AS g FROM regions WHERE id % 3 <> 0
