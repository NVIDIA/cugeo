SELECT replace(a || b, 'a', '') AS k, count(*) AS n FROM texts WHERE replace(a, 'a', '') <> 'bnn' OR b IS NULL GROUP BY replace(a || b, 'a', '')
