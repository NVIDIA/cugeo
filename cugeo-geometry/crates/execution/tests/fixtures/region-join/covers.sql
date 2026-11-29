SELECT p.p_id, z.z_id FROM parcels p JOIN zones z
  ON ST_Covers(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom))
