SELECT s.id, s.owner, ST_MakeValid(ST_GeomFromWKB(s.g)) FROM shapes s WHERE s.k BETWEEN 2 AND 9 AND s.owner IS NOT NULL
