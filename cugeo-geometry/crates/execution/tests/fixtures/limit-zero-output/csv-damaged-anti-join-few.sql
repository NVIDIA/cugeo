SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_csv d WHERE NOT EXISTS (SELECT 1 FROM points p WHERE ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.geometry), 1.0)) LIMIT 3
) s
