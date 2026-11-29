SELECT b, sum(COALESCE(d, 0)) AS s, max(COALESCE(d, i8)) AS m, count(*) AS n FROM vals GROUP BY b
