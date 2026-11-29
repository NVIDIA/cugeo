SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_csv d WHERE ST_Intersects(ST_GeomFromWKB(d.geometry), ST_MakeEnvelope(0, 0, 1, 1)) LIMIT 2
) s
