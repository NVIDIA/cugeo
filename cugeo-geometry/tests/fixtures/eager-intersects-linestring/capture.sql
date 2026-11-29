BEGIN READ ONLY;
COPY (
    WITH cases(family, slot, name, line_text, other_text) AS (VALUES
        ('point', 0, 'interior', 'LINESTRING(0 0,4 0)', 'POINT(2 0)'),
        ('point', 1, 'endpoint', 'LINESTRING(0 0,4 0)', 'POINT(4 0)'),
        ('point', 2, 'off-line', 'LINESTRING(0 0,4 0)', 'POINT(2 1)'),
        ('point', 3, 'point-empty', 'LINESTRING(0 0,4 0)', 'POINT EMPTY'),
        ('point', 4, 'line-empty', 'LINESTRING EMPTY', 'POINT(2 0)'),
        ('point', 5, 'line-null', NULL, 'POINT(2 0)'),
        ('point', 6, 'point-null', 'LINESTRING(0 0,4 0)', NULL),
        ('polygon', 0, 'cross', 'LINESTRING(-1 2,5 2)', 'POLYGON((0 0,4 0,4 4,0 4,0 0))'),
        ('polygon', 1, 'vertex-only', 'LINESTRING(-1 -1,0 0)', 'POLYGON((0 0,4 0,4 4,0 4,0 0))'),
        ('polygon', 2, 'outside', 'LINESTRING(-2 -1,-1 -1)', 'POLYGON((0 0,4 0,4 4,0 4,0 0))'),
        ('polygon', 3, 'inside-hole', 'LINESTRING(1.5 1.5,2.5 2.5)', 'POLYGON((0 0,4 0,4 4,0 4,0 0),(1 1,1 3,3 3,3 1,1 1))'),
        ('polygon', 4, 'boundary-segment', 'LINESTRING(1 4,3 4)', 'POLYGON((0 0,4 0,4 4,0 4,0 0))'),
        ('polygon', 5, 'polygon-empty', 'LINESTRING(-1 2,5 2)', 'POLYGON EMPTY'),
        ('polygon', 6, 'line-empty', 'LINESTRING EMPTY', 'POLYGON((0 0,4 0,4 4,0 4,0 0))'),
        ('polygon', 7, 'line-null', NULL, 'POLYGON((0 0,4 0,4 4,0 4,0 0))'),
        ('polygon', 8, 'polygon-null', 'LINESTRING(-1 2,5 2)', NULL),
        ('multipolygon', 0, 'inside-second-member', 'LINESTRING(6 1,7 1)', 'MULTIPOLYGON(((0 0,2 0,2 2,0 2,0 0)),((5 0,8 0,8 3,5 3,5 0)))'),
        ('multipolygon', 1, 'between-members', 'LINESTRING(3 1,4 1)', 'MULTIPOLYGON(((0 0,2 0,2 2,0 2,0 0)),((5 0,8 0,8 3,5 3,5 0)))'),
        ('multipolygon', 2, 'multipolygon-empty', 'LINESTRING(6 1,7 1)', 'MULTIPOLYGON EMPTY'),
        ('multipolygon', 3, 'line-empty', 'LINESTRING EMPTY', 'MULTIPOLYGON(((0 0,2 0,2 2,0 2,0 0)),((5 0,8 0,8 3,5 3,5 0)))'),
        ('multipolygon', 4, 'line-null', NULL, 'MULTIPOLYGON(((0 0,2 0,2 2,0 2,0 0)),((5 0,8 0,8 3,5 3,5 0)))')
    ), operands AS (
        SELECT family, slot, name, ST_GeomFromText(line_text, 0) as a,
               ST_GeomFromText(other_text, 0) as b FROM cases
    )
    SELECT family, slot, name, encode(ST_AsBinary(a,'NDR'),'hex') line_wkb,
           encode(ST_AsBinary(b,'NDR'),'hex') other_wkb,
           ST_Intersects(a,b) forward, ST_Intersects(b,a) reverse,
           COALESCE(ST_Intersects(a,b),false) eager
    FROM operands ORDER BY family, slot
) TO STDOUT WITH (FORMAT csv, DELIMITER E'\t', HEADER true, NULL '\N');
ROLLBACK;
