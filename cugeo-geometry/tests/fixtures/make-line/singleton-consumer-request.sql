-- ST_Intersects
SELECT ST_Intersects(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_Contains
SELECT ST_Contains(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_Within
SELECT ST_Within(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_Covers
SELECT ST_Covers(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_CoveredBy
SELECT ST_CoveredBy(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_Touches
SELECT ST_Touches(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_Equals
SELECT ST_Equals(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_Distance
SELECT ST_Distance(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')),ST_GeomFromText('POINT(3 4)'));

-- ST_Boundary
SELECT encode(ST_AsEWKB(ST_Boundary(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')))), 'hex');

-- ST_Envelope
SELECT encode(ST_AsEWKB(ST_Envelope(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')))), 'hex');

-- ST_ConvexHull
SELECT encode(ST_AsEWKB(ST_ConvexHull(ST_MakeLine(ST_GeomFromText('POINT EMPTY'),ST_GeomFromText('POINT(3 4)')))), 'hex');
