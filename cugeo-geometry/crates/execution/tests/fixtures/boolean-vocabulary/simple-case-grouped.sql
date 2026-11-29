SELECT k, count(*) AS n FROM (SELECT CASE i8 % 2 WHEN 0 THEN 'even' WHEN 1 THEN 'odd' END AS k FROM vals) s GROUP BY k
