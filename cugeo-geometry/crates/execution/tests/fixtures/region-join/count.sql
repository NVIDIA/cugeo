SELECT COUNT(*) AS n FROM parcels p JOIN zones z ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom))
