SELECT COUNT(*) AS n
FROM damaged_shp a LEFT JOIN (
  SELECT d.d_id FROM damaged_shp d WHERE ST_Intersects(ST_GeomFromWKB(d.geometry), ST_MakeEnvelope(0, 0, 1, 1)) LIMIT 0
) z ON a.d_id = z.d_id
