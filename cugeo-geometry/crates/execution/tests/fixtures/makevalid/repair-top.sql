SELECT s.id, s.owner, ST_MakeValid(ST_GeomFromWKB(s.g)) FROM shapes s ORDER BY s.k DESC, s.id LIMIT 7
