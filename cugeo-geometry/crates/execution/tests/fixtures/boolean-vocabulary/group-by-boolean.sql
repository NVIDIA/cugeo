SELECT b, count(*) AS n, bool_or(c) AS o FROM vals GROUP BY b
