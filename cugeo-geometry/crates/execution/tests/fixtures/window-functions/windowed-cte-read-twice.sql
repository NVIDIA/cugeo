WITH w AS (SELECT id, g, ROW_NUMBER() OVER (PARTITION BY g ORDER BY id) AS rn FROM wt)
SELECT a.id, b.id FROM w a JOIN w b ON a.g = b.g AND a.rn = b.rn + 1
