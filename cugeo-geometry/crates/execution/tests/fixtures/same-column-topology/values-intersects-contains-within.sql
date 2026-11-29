SELECT p.p_id, ST_Intersects(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom)) AS intersects, ST_Contains(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom)) AS contains, ST_Within(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(p.p_geom)) AS within
FROM parcels p
