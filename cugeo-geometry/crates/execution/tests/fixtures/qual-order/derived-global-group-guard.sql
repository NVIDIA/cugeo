SELECT q FROM (SELECT count(*) AS n, sum(a) / (count(*) - 2) AS q FROM qa) d WHERE n <> 2
