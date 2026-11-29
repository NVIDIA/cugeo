SELECT n.id, n.label, n.other AS g, p.tag FROM n LEFT JOIN p ON ST_DWithin(n.other, ST_GeomFromWKB(p.geometry), 0.0)
