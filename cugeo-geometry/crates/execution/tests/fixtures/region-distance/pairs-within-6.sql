SELECT p.p_id, z.z_id, ST_Distance(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom)) AS d
FROM parcels p JOIN zones z ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom), 6)
