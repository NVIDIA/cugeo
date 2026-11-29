SELECT a.id FROM mpoint a ORDER BY ST_GeomFromWKB(a.geometry), a.id
