SELECT a.id FROM mpoly a ORDER BY ST_GeomFromWKB(a.geometry), a.id
