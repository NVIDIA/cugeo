SELECT id, COALESCE(q, 99) > 0 OR id > 0 AS v FROM (SELECT id, a / b AS q FROM qa) d ORDER BY id
