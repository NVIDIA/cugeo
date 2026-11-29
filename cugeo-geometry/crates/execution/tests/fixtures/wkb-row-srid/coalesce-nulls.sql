SELECT p.id, COALESCE(ST_GeomFromWKB(p.geometry), ST_GeomFromWKB(q.geometry)) AS g FROM wgsnull p JOIN mercnull q ON p.id = q.id
