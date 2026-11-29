SELECT p.p_id, z.z_id, y.z_id
FROM parcels p JOIN zones z ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom))
JOIN zones y ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(y.z_geom))
 AND y.z_id < z.z_id
