SELECT k, q FROM (SELECT k, count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa GROUP BY k) d WHERE n = 2
