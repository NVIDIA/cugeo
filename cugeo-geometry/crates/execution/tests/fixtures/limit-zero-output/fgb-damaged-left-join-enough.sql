SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged_fgb d LEFT JOIN points p ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.geometry), 1.0) LIMIT 2
) s
