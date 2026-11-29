SELECT l.id, ST_AsBinary(ST_GeomFromWKB(r.geom), 'XDR') AS b FROM shapes l JOIN shapes r ON l.id = r.id + 1
