SELECT z.name, s.id, ST_MakeValid(ST_GeomFromWKB(s.g)) FROM zones z LEFT JOIN shapes s ON s.k = z.k
