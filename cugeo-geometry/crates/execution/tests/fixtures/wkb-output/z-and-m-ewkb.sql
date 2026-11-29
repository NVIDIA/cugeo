SELECT id, ST_AsEWKB(ST_GeomFromWKB(geom), 'XDR') AS e FROM solids
