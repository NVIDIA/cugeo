SELECT COUNT(*) AS n
FROM (
  SELECT 1 FROM points p CROSS JOIN LATERAL (SELECT 1 FROM zones z ORDER BY ST_GeomFromWKB(p.p_geom) <-> ST_GeomFromWKB(z.z_geom) LIMIT 2) n LIMIT 112
) s
