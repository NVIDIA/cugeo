SELECT COALESCE(t, '?') AS k, count(*) AS n, sum(COALESCE(i8, 10)) AS s FROM vals GROUP BY COALESCE(t, '?')
