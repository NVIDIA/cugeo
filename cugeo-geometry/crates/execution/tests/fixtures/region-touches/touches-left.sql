SELECT p.p_id, COUNT(z.z_id) AS n
FROM parcels p LEFT JOIN zones z
  ON ST_Touches(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom))
GROUP BY p.p_id
