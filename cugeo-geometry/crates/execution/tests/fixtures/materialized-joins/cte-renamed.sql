WITH located AS (SELECT z.z_zonekey AS zk, b.b_buildingkey AS bk, b.b_boundary AS bg
  FROM zone z JOIN building b ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary)) WHERE z.z_region = 'AZ')
SELECT located.zk, COUNT(*) AS n
FROM trip t JOIN located ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(located.bg), 0.5)
GROUP BY located.zk
ORDER BY located.zk
