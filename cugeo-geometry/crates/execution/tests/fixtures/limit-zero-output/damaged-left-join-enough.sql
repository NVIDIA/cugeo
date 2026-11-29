SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM damaged d LEFT JOIN points p ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.d_geom), 1.0) LIMIT 2
) s
