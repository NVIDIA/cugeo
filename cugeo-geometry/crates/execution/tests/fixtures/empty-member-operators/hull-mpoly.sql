SELECT a.id, ST_ConvexHull(ST_GeomFromWKB(a.geometry)) AS g FROM mpoly a
