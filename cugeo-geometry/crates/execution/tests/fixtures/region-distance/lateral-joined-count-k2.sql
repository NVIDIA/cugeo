SELECT z.z_id, COUNT(*) AS n, MIN(ST_Distance(ST_GeomFromWKB(z.z_geom), n.g)) AS nearest
FROM zones z JOIN zones c ON z.z_id = c.z_id
CROSS JOIN LATERAL (
  SELECT ST_GeomFromWKB(p.p_geom) AS g FROM parcels p
  ORDER BY ST_GeomFromWKB(z.z_geom) <-> ST_GeomFromWKB(p.p_geom)
  LIMIT 2
) n
GROUP BY z.z_id
ORDER BY z.z_id
