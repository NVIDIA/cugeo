SELECT p.p_id, ST_Distance(ST_GeomFromWKB(p.p_geom), n.g) AS d
FROM parcels p,
LATERAL (
  SELECT ST_GeomFromWKB(z.z_geom) AS g FROM zones z
  ORDER BY ST_GeomFromWKB(p.p_geom) <-> ST_GeomFromWKB(z.z_geom)
  LIMIT 20
) n
