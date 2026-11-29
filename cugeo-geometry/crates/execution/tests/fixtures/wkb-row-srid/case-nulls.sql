SELECT p.id, CASE WHEN p.id = 1 THEN ST_GeomFromWKB(p.geometry) ELSE ST_GeomFromWKB(q.geometry) END AS g FROM wgsnull p JOIN mercnull q ON p.id = q.id
