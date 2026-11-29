SELECT p.p_id, ST_Distance(ST_GeomFromText('POLYGON ((95 3, 99 7, 95 11, 91 7, 95 3))'), ST_GeomFromWKB(p.p_geom)) AS d
FROM parcels p
