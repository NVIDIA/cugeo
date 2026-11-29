SELECT z.z_id, ST_Distance(ST_GeomFromWKB(z.z_geom), n.g) AS d
FROM zones z
CROSS JOIN LATERAL (
  SELECT ST_GeomFromWKB(p.p_geom) AS g FROM parcels p
  WHERE p.p_id % 3 <> 0
  ORDER BY ST_Distance(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom))
  LIMIT 2
) n
WHERE z.z_id <> 2
