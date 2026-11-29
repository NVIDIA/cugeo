SELECT s.id, p.id FROM shapes s JOIN probes p ON ST_Intersects(ST_MakeValid(ST_GeomFromWKB(s.g)), ST_GeomFromWKB(p.g))
