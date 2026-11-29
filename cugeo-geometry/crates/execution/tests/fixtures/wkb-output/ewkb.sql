SELECT id, ST_AsEWKB(ST_GeomFromWKB(geom)) AS e, ST_AsEWKB(ST_GeomFromWKB(geom), 'XDR') AS xdr, ST_AsEWKB(ST_GeomFromWKB(geom), 'ndr') AS ndr FROM shapes
