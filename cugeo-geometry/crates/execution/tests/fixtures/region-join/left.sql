SELECT p.p_id, COUNT(z.z_id) AS n
FROM parcels p LEFT JOIN zones z
  ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom))
GROUP BY p.p_id
