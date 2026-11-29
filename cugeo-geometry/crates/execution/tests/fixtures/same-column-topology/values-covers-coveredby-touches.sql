SELECT p.p_id, ST_Covers(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom)) AS covers, ST_CoveredBy(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom)) AS coveredby, ST_Touches(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom)) AS touches
FROM parcels p
