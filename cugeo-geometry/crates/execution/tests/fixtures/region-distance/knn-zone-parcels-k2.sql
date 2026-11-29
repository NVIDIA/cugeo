SELECT z.z_id, ST_Distance(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom)) AS d
FROM zones z JOIN parcels p ON ST_KNN(ST_GeomFromWKB(z.z_geom), ST_GeomFromWKB(p.p_geom), 2, FALSE)
