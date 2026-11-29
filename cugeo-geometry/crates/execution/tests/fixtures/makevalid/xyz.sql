SELECT z.id, ST_MakeValid(ST_GeomFromWKB(z.g)) FROM zs z
