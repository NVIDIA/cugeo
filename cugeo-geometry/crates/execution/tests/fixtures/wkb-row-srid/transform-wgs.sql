SELECT id, ST_Transform(ST_GeomFromWKB(geometry), 3857) AS g FROM wgs
