SELECT COALESCE(q, 99) AS v FROM (SELECT id, a / b AS q FROM qa) d WHERE id = 2
