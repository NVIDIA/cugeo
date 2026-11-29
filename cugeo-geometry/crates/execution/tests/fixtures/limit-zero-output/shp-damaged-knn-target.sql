SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p CROSS JOIN LATERAL (SELECT d.d_id FROM damaged_shp d ORDER BY ST_GeomFromWKB(p.p_geom) <-> ST_GeomFromWKB(d.geometry) LIMIT 2) k LIMIT 1
) s
