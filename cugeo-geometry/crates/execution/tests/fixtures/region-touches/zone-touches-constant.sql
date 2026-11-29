SELECT z.z_id FROM zones z WHERE ST_Touches(ST_GeomFromWKB(z.z_geom), ST_GeomFromText('POLYGON((10 0, 20 0, 20 10, 10 10, 10 0))'))
