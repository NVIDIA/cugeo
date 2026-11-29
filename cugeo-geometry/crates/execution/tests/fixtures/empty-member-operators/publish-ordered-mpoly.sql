SELECT a.id, ST_GeomFromWKB(a.geometry) AS g FROM mpoly a ORDER BY ST_GeomFromWKB(a.geometry), a.id
