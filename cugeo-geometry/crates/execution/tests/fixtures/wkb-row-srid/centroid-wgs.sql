SELECT id, ST_Centroid(ST_GeomFromWKB(geometry)) AS g FROM wgs
