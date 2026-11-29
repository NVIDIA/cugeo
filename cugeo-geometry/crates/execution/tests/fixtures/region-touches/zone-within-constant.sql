SELECT z.z_id FROM zones z WHERE ST_Within(ST_GeomFromWKB(z.z_geom), ST_GeomFromText('POLYGON((-1 -1, 16 -1, 16 11, -1 11, -1 -1))'))
