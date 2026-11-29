SELECT a.id, m.id, ST_Area(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(m.g))) AS o FROM ra a LEFT JOIN masks m ON ST_Area(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(m.g))) > 1
