SELECT id, COALESCE(q, 99) AS v FROM (SELECT id, b, a / b AS q FROM qa) d WHERE b <> 0 ORDER BY id
