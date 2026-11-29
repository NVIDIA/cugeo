SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), NULL::text) FROM shapes s
