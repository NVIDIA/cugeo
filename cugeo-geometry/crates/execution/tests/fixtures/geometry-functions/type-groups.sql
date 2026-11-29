SELECT ST_GeometryType(ST_GeomFromWKB(geom)) AS t, count(*) AS c, sum(ST_NPoints(ST_GeomFromWKB(geom))) AS n, max(ST_XMax(ST_GeomFromWKB(geom))) AS x FROM shapes GROUP BY 1
