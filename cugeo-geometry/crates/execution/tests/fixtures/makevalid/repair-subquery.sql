SELECT t.id, t.r FROM (SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g)) AS r FROM shapes s) t WHERE t.id % 2 = 0 ORDER BY t.id
