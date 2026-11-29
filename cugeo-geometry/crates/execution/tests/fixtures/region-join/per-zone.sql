SELECT z.z_id, z.z_name, COUNT(*) AS n
FROM parcels p JOIN zones z ON ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(z.z_geom))
GROUP BY z.z_id, z.z_name
ORDER BY n DESC, z.z_id
