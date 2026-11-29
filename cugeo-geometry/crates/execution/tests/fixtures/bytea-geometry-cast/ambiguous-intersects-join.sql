SELECT a.id, b.id FROM shapes a JOIN shapes b ON ST_Intersects(a.geom, b.geom)
