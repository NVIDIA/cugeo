SELECT x, y, t, d, q FROM (SELECT qa.id AS x, qb.id AS y, qa.t, qb.d, qa.b, qa.a / qa.b AS q FROM qa JOIN qb ON qa.k = qb.k) j WHERE b <> 0 ORDER BY x, y
