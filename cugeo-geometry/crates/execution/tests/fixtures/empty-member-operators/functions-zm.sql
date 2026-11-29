SELECT a.id, ST_GeometryType(ST_GeomFromWKB(a.geometry)) AS t, ST_NPoints(ST_GeomFromWKB(a.geometry)) AS n, ST_IsEmpty(ST_GeomFromWKB(a.geometry)) AS e FROM zm a
