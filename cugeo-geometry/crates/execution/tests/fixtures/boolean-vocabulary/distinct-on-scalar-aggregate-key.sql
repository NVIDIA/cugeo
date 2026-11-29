SELECT DISTINCT ON ((SELECT max(f) FROM vals)) 1 AS chosen FROM vals
