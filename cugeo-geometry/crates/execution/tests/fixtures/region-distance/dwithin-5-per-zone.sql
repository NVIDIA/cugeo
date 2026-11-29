SELECT z.z_id, COUNT(*) AS n
FROM zones z JOIN parcels p ON ST_DWithin(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom), 5)
GROUP BY z.z_id
ORDER BY z.z_id
