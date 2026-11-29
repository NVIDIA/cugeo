SELECT a.id FROM mline a ORDER BY ST_GeomFromWKB(a.geometry), a.id
