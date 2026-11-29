SELECT z.z_zonekey, COUNT(*) AS n
FROM building b JOIN zone z ON ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary))
JOIN trip t ON ST_DWithin(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(t.t_pickuploc), 0.5)
WHERE z.z_region = 'AZ'
GROUP BY z.z_zonekey
ORDER BY n DESC, z.z_zonekey
