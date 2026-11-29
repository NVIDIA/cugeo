SELECT b, CASE WHEN count(*) > 10 THEN sum(i8) END AS s, COALESCE(NULL, sum(i8)) AS c FROM vals GROUP BY b
