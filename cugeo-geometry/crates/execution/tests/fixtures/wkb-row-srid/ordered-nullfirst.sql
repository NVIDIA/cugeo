SELECT id, ST_GeomFromWKB(geometry) AS g FROM nullfirst ORDER BY id DESC
