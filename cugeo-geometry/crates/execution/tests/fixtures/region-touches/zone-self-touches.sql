SELECT a.z_id, b.z_id FROM zones a JOIN zones b
  ON ST_Touches(ST_GeomFromWKB(a.z_geom), ST_GeomFromWKB(b.z_geom))
