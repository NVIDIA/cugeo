SELECT n.rid, q.ride_id
FROM (SELECT ride_id AS rid, footprint AS fp, origin,
             ST_Distance(ST_GeomFromWKB(origin), ST_GeomFromText('POINT (0 0)')) AS d
      FROM rides
      WHERE ST_DWithin(ST_GeomFromWKB(origin), ST_GeomFromText('POINT (0 0)'), 20)
      ORDER BY d LIMIT 4) n
JOIN rides q ON ST_Within(ST_GeomFromWKB(n.origin), ST_GeomFromWKB(q.footprint))
ORDER BY n.rid, q.ride_id
