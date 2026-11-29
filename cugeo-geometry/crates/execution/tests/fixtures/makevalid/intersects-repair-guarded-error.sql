SELECT s.id, p.id FROM shapes s JOIN probes p ON (s.id = 15 OR p.id < 0) AND ST_Intersects(ST_MakeValid(ST_GeomFromWKB(s.g), 'method=unknown'), ST_GeomFromWKB(p.g))
