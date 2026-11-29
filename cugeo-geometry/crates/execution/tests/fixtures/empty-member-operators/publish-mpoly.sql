SELECT a.id, ST_GeomFromWKB(a.geometry) AS g FROM mpoly a
