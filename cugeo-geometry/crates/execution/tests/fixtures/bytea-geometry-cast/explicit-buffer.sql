SELECT id, ST_XMin(ST_Buffer(geom::geometry, 1.0)), ST_XMax(ST_Buffer(geom::geometry, 1.0)) FROM shapes WHERE id <> 3
