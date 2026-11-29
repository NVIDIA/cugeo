SELECT tt.id, tu.id, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt LEFT JOIN tu ON tu.ts = tt.dt
