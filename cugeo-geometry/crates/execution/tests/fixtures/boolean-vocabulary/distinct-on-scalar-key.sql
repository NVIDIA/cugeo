SELECT DISTINCT ON ((SELECT id FROM vals WHERE id = 1)) 1 AS chosen FROM vals
