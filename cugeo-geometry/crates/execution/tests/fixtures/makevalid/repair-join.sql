SELECT z.name, s.id, ST_MakeValid(ST_GeomFromWKB(s.g)) FROM shapes s JOIN zones z ON z.k = s.k
