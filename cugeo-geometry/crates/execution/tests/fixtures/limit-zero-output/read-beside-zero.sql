SELECT COUNT(*) AS n
FROM keys a LEFT JOIN (
  SELECT b.k_id FROM keys b LIMIT 0
) z ON a.k_id = z.k_id
