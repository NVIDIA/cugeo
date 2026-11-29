SELECT i8 AS k, bool_and(b) AS a, bool_or(c) AS o, bool_and(b IS NOT NULL) AS p, count(*) AS n FROM vals GROUP BY i8
