SELECT p.id, s.id, s.owner FROM probes p LEFT JOIN shapes s ON ST_Intersects(ST_GeomFromWKB(p.g), ST_MakeValid(ST_GeomFromWKB(s.g)))
