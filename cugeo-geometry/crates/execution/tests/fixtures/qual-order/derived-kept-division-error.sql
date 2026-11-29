SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa) d WHERE id = 2
