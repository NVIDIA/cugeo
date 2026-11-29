SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa LIMIT 12) d WHERE b <> 0
