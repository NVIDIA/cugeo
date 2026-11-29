SELECT a.id AS a, b.id AS b FROM mpoly a JOIN probes b ON ST_Intersects(ST_GeomFromWKB(b.geometry), ST_GeomFromWKB(a.geometry))
