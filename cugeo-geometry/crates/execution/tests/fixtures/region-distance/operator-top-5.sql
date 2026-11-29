SELECT p.p_id, ST_Distance(ST_GeomFromWKB(p.p_geom), ST_GeomFromText('POINT (33 4)')) AS d
FROM parcels p
ORDER BY ST_GeomFromWKB(p.p_geom) <-> ST_GeomFromText('POINT (33 4)'), p.p_id
LIMIT 5
