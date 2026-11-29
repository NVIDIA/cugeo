SELECT COUNT(*) AS n FROM parcels p JOIN zones z ON ST_Within(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom))
