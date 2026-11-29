SELECT id, ST_GeometryType(ST_GeomFromWKB(geometry)) AS t, ST_NPoints(ST_GeomFromWKB(geometry)) AS n, ST_XMin(ST_GeomFromWKB(geometry)) AS x0, ST_YMax(ST_GeomFromWKB(geometry)) AS y1 FROM members
