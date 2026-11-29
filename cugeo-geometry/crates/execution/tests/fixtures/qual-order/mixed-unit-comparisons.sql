SELECT id, ST_X(ST_GeomFromWKB(qa.geom)), tsm = tsu, tsm < tsu, tsm <= tsu, tsu < tsm, tsu <= tsm, tsm <> tsu, tsm IS NOT DISTINCT FROM tsu, tsm IS DISTINCT FROM tsu FROM qa
