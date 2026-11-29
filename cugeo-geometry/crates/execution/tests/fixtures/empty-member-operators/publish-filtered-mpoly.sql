SELECT a.id, ST_GeomFromWKB(a.geometry) AS g FROM mpoly a WHERE NOT ST_IsEmpty(ST_GeomFromWKB(a.geometry)) AND a.id % 3 <> 0
