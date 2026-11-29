SELECT id, q
FROM (SELECT id, b, a / b AS q FROM qa ORDER BY id) AS d
WHERE b <> 0 ORDER BY id
