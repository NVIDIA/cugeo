SELECT z.z_id, ST_Distance(ST_GeomFromWKB(z.z_geom), ST_GeomFromText('POINT (86 7)')) AS d
FROM zones z
