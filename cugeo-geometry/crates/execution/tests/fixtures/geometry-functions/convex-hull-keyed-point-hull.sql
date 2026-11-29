SELECT ST_NPoints(ST_ConvexHull(ST_GeomFromWKB(path))) AS k, ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(a)))) AS h FROM tracks GROUP BY 1
