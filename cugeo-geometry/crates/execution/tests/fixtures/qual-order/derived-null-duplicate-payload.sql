SELECT k, t2, h, q FROM (SELECT id, k, t2, h, b, a / b AS q FROM qa) d WHERE b <> 0 ORDER BY id
