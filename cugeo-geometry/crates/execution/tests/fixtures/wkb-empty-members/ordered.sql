SELECT id, ST_GeomFromWKB(geometry) AS g FROM regions ORDER BY ST_GeomFromWKB(geometry), id
