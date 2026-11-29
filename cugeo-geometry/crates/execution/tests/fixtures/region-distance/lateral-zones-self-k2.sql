SELECT a.z_id, AVG(ST_Distance(ST_GeomFromWKB(a.z_geom), n.g)) AS nearest
FROM zones a
JOIN LATERAL (
  SELECT ST_GeomFromWKB(c.z_geom) AS g FROM zones c
  ORDER BY ST_GeomFromWKB(a.z_geom) <-> ST_GeomFromWKB(c.z_geom)
  LIMIT 2
) n ON TRUE
GROUP BY a.z_id
ORDER BY nearest DESC, a.z_id
