WITH n(ord,id,label,g) AS (VALUES
(0,0,'point',NULL::geometry),
(1,0,'point',ST_GeomFromEWKB(decode('010100000000000000000014400000000000001440', 'hex'))),
(2,2,NULL,ST_GeomFromEWKB(decode('0101000000000000000000f87f000000000000f87f', 'hex'))),
(3,0,'point',ST_GeomFromEWKB(decode('010100000000000000000014400000000000001440', 'hex'))),
(4,1,'point-empty',NULL::geometry),
(5,0,'point',ST_GeomFromEWKB(decode('010100000000000000000014400000000000001440', 'hex'))),
(6,0,NULL,ST_GeomFromEWKB(decode('010100000000000000000014400000000000001440', 'hex')))), p(ord,tag,g) AS (VALUES
(0,'near-a',ST_MakePoint(5,5)),
(1,'near-b',ST_MakePoint(5,5)),
(2,'away',ST_MakePoint(19,19)),
(3,'missing',NULL::geometry)) SELECT n.id, n.label, upper(encode(ST_AsEWKB(n.g),'hex')), p.tag FROM n LEFT JOIN p ON ST_DWithin(n.g,p.g,0.0) ORDER BY n.ord,p.ord;
