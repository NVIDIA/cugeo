SELECT id, q, rn
FROM (SELECT id, b, a / b AS q,
             row_number() OVER (PARTITION BY b ORDER BY id) AS rn
      FROM qa) AS d
WHERE b <> 0 ORDER BY id
