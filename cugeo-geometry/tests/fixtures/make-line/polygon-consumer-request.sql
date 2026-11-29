-- inside_singleton
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- inside_singleton_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- inside_repeated
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT(3 4)'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- inside_repeated_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT(3 4)'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- edge_singleton
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(0 4)')) AS g) q;
-- edge_singleton_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(0 4)')) AS g) q;
-- edge_repeated
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT(0 4)'),ST_GeomFromText('POINT(0 4)')) AS g) q;
-- edge_repeated_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT(0 4)'),ST_GeomFromText('POINT(0 4)')) AS g) q;
-- outside_singleton
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(11 4)')) AS g) q;
-- outside_singleton_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(11 4)')) AS g) q;
-- outside_repeated
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT(11 4)'),ST_GeomFromText('POINT(11 4)')) AS g) q;
-- outside_repeated_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0))') AS p, ST_MakeLine(ST_GeomFromText('POINT(11 4)'),ST_GeomFromText('POINT(11 4)')) AS g) q;
-- hole_singleton
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- hole_singleton_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- hole_repeated
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT(3 4)'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- hole_repeated_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT(3 4)'),ST_GeomFromText('POINT(3 4)')) AS g) q;
-- hole_edge_singleton
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(2 4)')) AS g) q;
-- hole_edge_singleton_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(2 4)')) AS g) q;
-- hole_edge_repeated
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT(2 4)'),ST_GeomFromText('POINT(2 4)')) AS g) q;
-- hole_edge_repeated_split_edge
SELECT ST_Contains(p,g) AS contains, ST_Within(g,p) AS within, ST_Covers(p,g) AS covers, ST_CoveredBy(g,p) AS covered_by, ST_Touches(p,g) AS touches, ST_Intersects(p,g) AS intersects FROM (SELECT ST_GeomFromText('POLYGON((0 0,10 0,10 5,10 10,0 10,0 0),(2 2,2 6,6 6,6 2,2 2))') AS p, ST_MakeLine(ST_GeomFromText('POINT(2 4)'),ST_GeomFromText('POINT(2 4)')) AS g) q;
