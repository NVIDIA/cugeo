SELECT (i8 % 7)::text AS k, count(*) AS n, sum(i4) AS s FROM vals GROUP BY (i8 % 7)::text
