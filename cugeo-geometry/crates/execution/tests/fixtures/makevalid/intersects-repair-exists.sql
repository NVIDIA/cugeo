SELECT p.id FROM probes p WHERE EXISTS (SELECT 1 FROM shapes s WHERE ST_Intersects(ST_MakeValid(ST_GeomFromWKB(s.g)), ST_GeomFromWKB(p.g)))
