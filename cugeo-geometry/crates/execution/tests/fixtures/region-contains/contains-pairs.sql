SELECT p.p_id, z.z_id FROM zones z JOIN parcels p ON ST_Contains(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom))
