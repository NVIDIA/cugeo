SELECT p.id AS pair, q.id AS point FROM pairs p JOIN points q ON ST_Equals(ST_GeomFromWKB(p.a), ST_GeomFromWKB(q.b))
