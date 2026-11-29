SELECT i8 > 2 AS big, c, count(*) AS n FROM vals GROUP BY i8 > 2, c
