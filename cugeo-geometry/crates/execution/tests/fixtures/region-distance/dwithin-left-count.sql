SELECT z.z_id, COUNT(p.p_id) AS n
FROM zones z LEFT JOIN parcels p
  ON ST_DWithin(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom), 1.5)
GROUP BY z.z_id
