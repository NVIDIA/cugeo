SELECT tt.id, tu.id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt JOIN tu ON tt.dt = tu.dt
