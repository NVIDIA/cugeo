SELECT min(ST_AsBinary(ST_GeomFromWKB(geom))) AS lo, max(ST_AsEWKB(ST_GeomFromWKB(geom), 'XDR')) AS hi FROM shapes
