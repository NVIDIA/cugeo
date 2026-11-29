SELECT s.id, ST_GeomFromWKB(s.g), ST_MakeValid(ST_GeomFromWKB(s.g)), ST_MakeValid(ST_GeomFromWKB(s.g)) FROM shapes s WHERE s.k > 4
