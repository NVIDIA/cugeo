SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_fgb d WHERE ST_GeomFromWKB(d.geometry) IS NULL LIMIT 2
) s
