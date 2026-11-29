SELECT COUNT(*) AS n
FROM (
  SELECT p.p_id FROM points p LIMIT 3
) s
