SELECT id, q FROM (SELECT id, b, q FROM (SELECT id, b, a / b AS q FROM qa) x) d WHERE b <> 0 ORDER BY id
