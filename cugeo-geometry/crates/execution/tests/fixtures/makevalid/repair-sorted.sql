SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g)) FROM shapes s ORDER BY s.id DESC
