SELECT k, q FROM (SELECT DISTINCT k, b, a / b AS q FROM qa WHERE b <> 0) d WHERE b <> 0 ORDER BY k, q
