WITH inputs(name,wkt) AS (VALUES ('point','POINT(2 3)'),('point_empty','POINT EMPTY'),('null',NULL::text),('shell','POLYGON((0 0,4 0,4 4,0 4,0 0))'),('reverse_shell','POLYGON((0 0,0 4,4 4,4 0,0 0))'),('hole','POLYGON((0 0,8 0,8 8,0 8,0 0),(2 2,2 3,3 3,3 2,2 2))'),('two_holes','POLYGON((0 0,8 0,8 8,0 8,0 0),(1 1,1 2,2 2,2 1,1 1),(4 4,4 5,5 5,5 4,4 4))'),('polygon_empty','POLYGON EMPTY'),('multi_one','MULTIPOLYGON(((0 0,4 0,4 4,0 4,0 0)))'),('multi_two','MULTIPOLYGON(((0 0,4 0,4 4,0 4,0 0)),((10 0,12 0,12 2,10 2,10 0)))'),('multi_hole','MULTIPOLYGON(((0 0,8 0,8 8,0 8,0 0),(2 2,2 3,3 3,3 2,2 2)),((10 0,12 0,12 2,10 2,10 0)))'),('multi_empty','MULTIPOLYGON EMPTY'),('multi_empty_members','MULTIPOLYGON(EMPTY,EMPTY)'),('multi_leading_empty','MULTIPOLYGON(EMPTY,((0 0,4 0,4 4,0 4,0 0)))'),('multi_trailing_empty','MULTIPOLYGON(((0 0,4 0,4 4,0 4,0 0)),EMPTY)'),('repeat_vertex','POLYGON((0 0,4 0,4 0,4 4,0 4,0 0))')), g AS (
SELECT name,ST_SetSRID(ST_GeomFromText(wkt),3857) g FROM inputs), b AS (
SELECT name,g,ST_Boundary(g) b FROM g)
SELECT json_agg(json_build_object('name',name,'input',ST_AsEWKT(g),
'input_ewkb',encode(ST_AsEWKB(g,'NDR'),'hex'),'valid',ST_IsValid(g),
'output',ST_AsEWKT(b),'type',ST_GeometryType(b),'empty',ST_IsEmpty(b),
'members',ST_NumGeometries(b),'points',ST_NPoints(b),
'output_wkb',encode(ST_AsBinary(b,'NDR'),'hex'),
'output_ewkb',encode(ST_AsEWKB(b,'NDR'),'hex'))) FROM b;