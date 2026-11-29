SELECT n, q FROM (SELECT count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa WHERE id < 0) d WHERE n <> 2
