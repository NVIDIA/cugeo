SELECT a.id, ST_Envelope(ST_GeomFromWKB(a.geometry)) AS g FROM mpoly a
