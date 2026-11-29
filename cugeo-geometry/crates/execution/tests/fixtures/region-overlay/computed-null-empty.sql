SELECT id, k, ST_IsEmpty(ST_Buffer(ST_GeomFromWKB(g), 0.5)), ST_IsEmpty(ST_GeomFromWKB(g)) FROM join_points
