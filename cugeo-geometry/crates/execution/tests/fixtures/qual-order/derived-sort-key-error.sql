SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa ORDER BY q) d WHERE id = 2
