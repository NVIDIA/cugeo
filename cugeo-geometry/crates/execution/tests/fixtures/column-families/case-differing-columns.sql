SELECT p.parcel_id, COUNT(*) AS n
FROM stations s JOIN parcels p
  ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(p."Shape"))
WHERE ST_X(ST_GeomFromWKB(p.shape)) > 3
GROUP BY p.parcel_id
ORDER BY p.parcel_id
