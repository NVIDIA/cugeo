SELECT t, max(GREATEST(i4, i8)) AS m, sum(LEAST(i4, 0)) AS s, GREATEST(max(i8), 3) AS g, count(*) AS n FROM vals GROUP BY t
