SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged d WHERE ST_Intersects(ST_GeomFromWKB(d.d_geom), ST_MakeEnvelope(0, 0, 1, 1)) LIMIT 1
) s
