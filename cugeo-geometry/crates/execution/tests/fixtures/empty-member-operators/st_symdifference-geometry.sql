SELECT a.id AS a, b.id AS b, ST_SymDifference(ST_GeomFromWKB(a.geometry), ST_GeomFromWKB(b.geometry)) AS g FROM mpoly a JOIN probes b ON a.id % 3 = b.id % 3
