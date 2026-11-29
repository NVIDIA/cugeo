SELECT p.p_id, q.p_id, z.z_id
FROM parcels p JOIN parcels q ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(q.p_geom))
JOIN zones z ON ST_Intersects(ST_GeomFromWKB(q.p_geom), ST_GeomFromWKB(z.z_geom))
