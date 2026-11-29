SELECT id, ST_Buffer(ST_GeomFromWKB(geom), 0.5, 'quad_segs=4') AS grown, ST_Buffer(ST_GeomFromWKB(geom), -0.25, 'quad_segs=4') AS eroded FROM shapes
