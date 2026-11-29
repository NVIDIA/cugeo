SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_csv d WHERE ST_DWithin(ST_GeomFromWKB(d.geometry), ST_MakePoint(0, 0), 1.0) LIMIT 0
) s
