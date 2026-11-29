SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_shp d CROSS JOIN LATERAL (SELECT 1 FROM points p ORDER BY ST_GeomFromWKB(d.geometry) <-> ST_GeomFromWKB(p.p_geom) LIMIT 2) k LIMIT 7
) s
