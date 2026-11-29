SELECT k, q FROM (SELECT k, count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa WHERE id < 0 GROUP BY k) d WHERE n <> 2 ORDER BY k
