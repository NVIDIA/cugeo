SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_csv d WHERE d.geometry IS NULL OR ST_IsEmpty(ST_GeomFromWKB(d.geometry)) LIMIT 0
) s
