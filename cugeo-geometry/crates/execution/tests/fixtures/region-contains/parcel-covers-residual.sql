SELECT p.p_id, z.z_id
FROM zones z JOIN parcels p
  ON ST_Covers(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom))
 AND p.p_id > z.z_id + 3
