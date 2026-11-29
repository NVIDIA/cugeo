SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM keys a JOIN keys b ON a.k_key = b.k_key LIMIT 114
) s
