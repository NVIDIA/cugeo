SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p WHERE p.p_id < 0 LIMIT 3
) s
