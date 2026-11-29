SELECT id, q FROM (SELECT id, b, a, a / b AS q FROM qa) d WHERE (b <> 0 AND a > 0) OR a IS NULL ORDER BY id
