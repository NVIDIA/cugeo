SELECT z.name, s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'method=unknown') FROM zones z LEFT JOIN shapes s ON z.k = s.k WHERE s.g IS NULL
