SELECT id, ST_X((SELECT geom FROM points WHERE id = 1)), ST_X((SELECT geom FROM points WHERE id = 3)), ST_X((SELECT geom FROM points WHERE id = 4)) FROM points
