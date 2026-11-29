SELECT ST_Covers(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom)) AS covers, COUNT(*) AS n
FROM parcels p
GROUP BY ST_Covers(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom))
