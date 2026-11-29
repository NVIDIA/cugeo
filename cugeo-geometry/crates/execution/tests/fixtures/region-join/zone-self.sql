SELECT y.z_id, z.z_id FROM zones y JOIN zones z
  ON ST_Intersects(ST_GeomFromWKB(y.z_geom), ST_GeomFromWKB(z.z_geom))
