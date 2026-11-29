SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM keys a JOIN keys b ON a.k_key = b.k_key WHERE a.k_id < 0 LIMIT 3
) s
