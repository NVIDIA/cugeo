SELECT t.id FROM (SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g)) AS r FROM shapes s) t WHERE NOT ST_IsEmpty(t.r)
