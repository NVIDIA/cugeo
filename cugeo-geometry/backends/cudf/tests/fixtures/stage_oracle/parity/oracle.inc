// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace stage_oracle {

inline constexpr std::size_t kHullSridRows = 30;
inline char const* const kHullSridGrp[] = {"interior", "interior", "interior", "interior", "zero", "zero", "zero", "wgs", "wgs", "wgs", "wgs", "wgs", "web", "web", "web", "nulls", "nulls", "empty_uniform", "empty_uniform", "empty_mixed", "empty_mixed", "empty_nonempty", "empty_nonempty", "interior", "interior", "nonfinite_null", "nonfinite_null", "nonfinite_zero", "nonfinite_zero", "nonfinite_zero"};
inline char const* const kHullSridPointWkb[] = {"0101000020e610000000000000000000000000000000000000", "0101000020e610000000000000000010400000000000000000", "0101000020e610000000000000000010400000000000000840", "0101000020e610000000000000000000000000000000000840", "010100000000000000000000000000000000000000", "010100000000000000000000400000000000000000", "010100000000000000000000000000000000000040", "0101000020e610000000000000000000000000000000000000", "0101000020e610000000000000000008400000000000000000", "0101000020e610000000000000000000000000000000000040", "0101000020e6100000000000000000f87f000000000000f87f", nullptr, "0101000020110f000000000000000000000000000000000000", "0101000020110f000000000000000010400000000000000000", "0101000020110f000000000000000000000000000000000040", nullptr, nullptr, "0101000020e6100000000000000000f87f000000000000f87f", "0101000020e6100000000000000000f87f000000000000f87f", "0101000000000000000000f87f000000000000f87f", "0101000020e6100000000000000000f87f000000000000f87f", "0101000020e610000000000000000000000000000000000000", "0101000020110f0000000000000000f87f000000000000f87f", "0101000020110f00000000000000000040000000000000f03f", nullptr, "0101000020e6100000000000000000f87f0000000000000000", nullptr, "0101000020e6100000000000000000f87f0000000000000000", nullptr, "0101000000000000000000f03f000000000000f03f"};
inline std::optional<std::int32_t> const kHullSridKeep[] = {{1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}, {0}, {1}, {1}, {1}, {1}, {1}, {1}};
inline char const* const k_parity_error_join_mixed_guarded_cells[] = {"1", "1"};
inline char const* const k_parity_error_pr_filter_mixed_guarded_cells[] = {"1"};
inline char const* const k_parity_pp_dwithin_fraction_cells[] = {"-5", "2", "3", "3", "5", "3", "7", "17", "10", "17"};
inline char const* const k_parity_pp_dwithin_srid_same_cells[] = {"2", "1"};
inline char const* const k_parity_pp_pj_srid_same_cells[] = {"3", "3"};
inline char const* const k_parity_pp_pj_empty_labels_guarded_cells[] = {"1", "1"};
inline char const* const k_parity_hull_srid_groups_cells[] = {"empty_uniform", "0", "2", "nulls", nullptr, "2", "web", "4", "3", "wgs", "3", "5", "zero", "2", "3"};
inline char const* const k_parity_hull_srid_guarded_cells[] = {"interior", "12", "5"};
inline char const* const k_parity_hull_srid_case_null_cells[] = {"interior", "12", "6"};
inline char const* const k_parity_hull_srid_nulls_cells[] = {"nulls", nullptr, "2"};
inline char const* const k_parity_hull_srid_nonfinite_null_cells[] = {"nonfinite_null", "0", "2"};
inline char const* const k_parity_rr_mapped_covers_pairs_cells[] = {"5", "-5", "7", "-7", "7", "-5"};
inline char const* const k_parity_rr_mapped_coveredby_pairs_cells[] = {"5", "-7", "5", "-5", "7", "-7"};

inline Case const kErrorParityCases[] = {
  {"error_filter_mixed_evaluated", "SELECT id FROM pp_trip_srid WHERE ST_DWithin(pickup, dropoff, 1::float8)", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_filter_mixed_empty", "SELECT id FROM pp_trip_srid_empty WHERE ST_DWithin(pickup, dropoff, 1::float8)", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_filter_mixed_nullonly", "SELECT id FROM pp_trip_srid WHERE id = 2 AND ST_DWithin(pickup, dropoff, 1::float8)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_filter_mixed_negative_precedence", "SELECT id FROM pp_trip_srid WHERE id = 4 AND ST_DWithin(pickup, dropoff, (-1)::float8)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"error_filter_mixed_null_radius", "SELECT id FROM pp_trip_srid WHERE id = 4 AND ST_DWithin(pickup, dropoff, NULL::float8)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_filter_mixed_guarded", "SELECT id FROM pp_trip_srid WHERE CASE WHEN id <> 4 THEN ST_DWithin(pickup, dropoff, 1::float8) ELSE false END", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_filter_negative_evaluated", "SELECT id FROM pp_trip WHERE ST_DWithin(pickup, dropoff, (-1)::float8)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"error_filter_negative_nullonly", "SELECT id FROM pp_trip WHERE id IN (31, 3) AND ST_DWithin(pickup, dropoff, (-1)::float8)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_filter_negative_emptyonly", "SELECT id FROM pp_trip WHERE id IN (27, 1) AND ST_DWithin(pickup, dropoff, (-1)::float8)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"error_filter_negative_guarded", "SELECT id FROM pp_trip WHERE CASE WHEN id < 0 THEN ST_DWithin(pickup, dropoff, (-1)::float8) ELSE false END", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_join_mixed_negative_precedence", "SELECT b.id, t.id FROM pp_bldg_srid b JOIN pp_trip_srid t ON ST_DWithin(t.pickup, b.geom, (-1)::float8)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"error_join_mixed_nullonly", "SELECT b.id, t.id FROM pp_bldg_srid b JOIN pp_trip_srid t ON ST_DWithin(t.pickup, b.geom, 1::float8) WHERE t.id = 2", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_join_mixed_guarded", "SELECT b.id, t.id FROM pp_bldg_srid b JOIN pp_trip_srid t ON ST_DWithin(t.pickup, b.geom, 1::float8) WHERE b.id = 1 AND t.id = 1", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 1, k_parity_error_join_mixed_guarded_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_join_mixed_null_radius", "SELECT b.id, t.id FROM pp_bldg_srid b JOIN pp_trip_srid t ON ST_DWithin(t.pickup, b.geom, NULL::float8)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_pr_filter_mixed_evaluated", "SELECT t.id FROM pp_trip_srid t WHERE ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), 1::float8)", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_pr_filter_mixed_empty", "SELECT t.id FROM pp_trip_srid_empty t WHERE t.id = 2 AND ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), 1::float8)", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_pr_filter_mixed_nullonly", "SELECT t.id FROM pp_trip_srid t WHERE t.id = 2 AND ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), 1::float8)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_pr_filter_mixed_negative_precedence", "SELECT t.id FROM pp_trip_srid t WHERE t.id = 3 AND ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), (-1)::float8)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"error_pr_filter_mixed_null_radius", "SELECT t.id FROM pp_trip_srid t WHERE t.id = 3 AND ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), NULL::float8)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_pr_filter_mixed_guarded", "SELECT t.id FROM pp_trip_srid t WHERE CASE WHEN t.id = 1 THEN ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), 1::float8) ELSE false END", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 1, k_parity_error_pr_filter_mixed_guarded_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_pr_filter_negative_empty", "SELECT t.id FROM pp_trip_srid_empty t WHERE t.id = 2 AND ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), (-1)::float8)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"error_pr_filter_negative_guarded", "SELECT t.id FROM pp_trip_srid_empty t WHERE CASE WHEN t.id < 0 THEN ST_DWithin(t.pickup, (SELECT geom FROM pp_bldg_srid WHERE id = 1), (-1)::float8) ELSE false END", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_dwithin_fraction", "SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, 0.75) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 5, k_parity_pp_dwithin_fraction_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_dwithin_negative", "SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, (-1)::float8) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"pp_dwithin_negative_empty", "SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, (-1)::float8) WHERE t.id IN (-1) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_dwithin_negative_nullonly", "SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, (-1)::float8) WHERE t.id IN (31, 3) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_dwithin_negative_emptyonly", "SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, (-1)::float8) WHERE t.id IN (27, 1) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"pp_dwithin_srid", "SELECT b.id, count(*) FROM pp_bldg_srid b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, 1::float8) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"pp_dwithin_srid_empty", "SELECT b.id, count(*) FROM pp_bldg_srid_empty b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, 1::float8) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"pp_dwithin_srid_same", "SELECT b.id, count(*) FROM pp_bldg_srid b JOIN pp_trip_srid t ON ST_DWithin(t.pickup, b.geom, 2::float8) WHERE b.id > 1 AND t.id = 3 GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 1, k_parity_pp_dwithin_srid_same_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_dwithin_null", "SELECT b.id, count(*) FROM pp_bldg b JOIN pp_trip t ON ST_DWithin(t.pickup, b.geom, NULL::float8) GROUP BY b.id", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_pj_negative", "SELECT a.id, b.id FROM pp_trip a JOIN pp_trip b ON ST_DWithin(a.pickup, b.dropoff, (-1)::float8)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"pp_pj_negative_nullonly", "SELECT a.id, b.id FROM pp_trip a JOIN pp_trip b ON ST_DWithin(a.pickup, b.dropoff, (-1)::float8) WHERE a.id IN (31, 3)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_pj_negative_emptyonly", "SELECT a.id, b.id FROM pp_trip a JOIN pp_trip b ON ST_DWithin(a.pickup, b.dropoff, (-1)::float8) WHERE a.id IN (27, 1, 31)", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"pp_pj_srid", "SELECT a.id, b.id FROM pp_trip_srid a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, 1::float8)", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"pp_pj_srid_same", "SELECT a.id, b.id FROM pp_trip_srid a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, 5::float8) WHERE a.id = 3 AND b.id = 3", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 1, k_parity_pp_pj_srid_same_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_pj_empty_labels_mixed", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, 1::float8) WHERE a.id = 2", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"pp_pj_empty_labels_same", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, 1::float8) WHERE a.id = 2 AND b.id = 3", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_pj_empty_labels_null", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.pickup, (-1)::float8) WHERE a.id = 2 AND b.id = 2", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_pj_empty_labels_negative", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, (-1)::float8) WHERE a.id = 2", "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS", nullptr},
  {"pp_pj_empty_labels_null_radius", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, NULL::float8) WHERE a.id = 2", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_pj_empty_labels_guarded", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, 5::float8) WHERE a.id = 1 AND b.id = 1", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 1, k_parity_pp_pj_empty_labels_guarded_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"pp_pj_empty_labels_swapped", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(b.dropoff, a.pickup, 1::float8) WHERE a.id = 2", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"pp_pj_empty_labels_zero", "SELECT a.id, b.id FROM pp_trip_srid_empty a JOIN pp_trip_srid b ON ST_DWithin(a.pickup, b.dropoff, 0::float8) WHERE a.id = 2", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_rr_uniform_coveredby_filter", "SELECT a.id FROM pp_bldg_srid_empty a WHERE a.id = 2 AND ST_CoveredBy(ST_SetSRID(a.geom, 4326), ST_SetSRID(a.geom, 0))", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_rr_uniform_coveredby_join", "SELECT a.id, b.id FROM (SELECT * FROM pp_bldg_srid_empty WHERE id = 2 OFFSET 0) a JOIN (SELECT * FROM pp_bldg_srid WHERE id = 1 OFFSET 0) b ON ST_CoveredBy(ST_SetSRID(a.geom, 4326), ST_SetSRID(b.geom, 0))", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_rr_uniform_covers_filter", "SELECT a.id FROM pp_bldg_srid_empty a WHERE a.id = 2 AND ST_Covers(ST_SetSRID(a.geom, 4326), ST_SetSRID(a.geom, 0))", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_rr_uniform_covers_join", "SELECT a.id, b.id FROM (SELECT * FROM pp_bldg_srid_empty WHERE id = 2 OFFSET 0) a JOIN (SELECT * FROM pp_bldg_srid WHERE id = 1 OFFSET 0) b ON ST_Covers(ST_SetSRID(a.geom, 4326), ST_SetSRID(b.geom, 0))", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_rr_per_value_coveredby_filter", "SELECT a.id FROM pp_bldg_srid_empty a WHERE a.id = 2 AND ST_CoveredBy(a.geom, ST_SetSRID(a.geom, 0))", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_rr_per_value_coveredby_join", "SELECT a.id, b.id FROM (SELECT * FROM pp_bldg_srid_empty WHERE id = 2 OFFSET 0) a JOIN (SELECT * FROM pp_bldg_srid WHERE id = 1 OFFSET 0) b ON ST_CoveredBy(a.geom, b.geom)", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"error_rr_per_value_covers_filter", "SELECT a.id FROM pp_bldg_srid_empty a WHERE a.id = 2 AND ST_Covers(a.geom, ST_SetSRID(a.geom, 0))", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "i", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"error_rr_per_value_covers_join", "SELECT a.id, b.id FROM (SELECT * FROM pp_bldg_srid_empty WHERE id = 2 OFFSET 0) a JOIN (SELECT * FROM pp_bldg_srid WHERE id = 1 OFFSET 0) b ON ST_Covers(a.geom, b.geom)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 0, nullptr, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"hull_srid_groups", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp IN ('zero','wgs','web','nulls','empty_uniform') GROUP BY grp", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "sfi", 5, k_parity_hull_srid_groups_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"hull_srid_mixed", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp = 'interior' GROUP BY grp", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "sfi", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"hull_srid_empty_mixed", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp = 'empty_mixed' GROUP BY grp", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "sfi", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"hull_srid_empty_nonempty", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp = 'empty_nonempty' GROUP BY grp", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "sfi", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"hull_srid_guarded", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp = 'interior' AND keep = 1 GROUP BY grp", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "sfi", 1, k_parity_hull_srid_guarded_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"hull_srid_case_null", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(CASE WHEN keep = 1 THEN pt ELSE NULL END))), count(*) FROM hp_srid WHERE grp = 'interior' GROUP BY grp", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "sfi", 1, k_parity_hull_srid_case_null_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"hull_srid_nulls", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp = 'nulls' GROUP BY grp", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "sfi", 1, k_parity_hull_srid_nulls_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"hull_srid_having", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp = 'interior' GROUP BY grp HAVING count(*) > 100", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "sfi", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"hull_srid_nonfinite_null", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp='nonfinite_null' GROUP BY grp", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "sfi", 1, k_parity_hull_srid_nonfinite_null_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"hull_srid_nonfinite_zero", "SELECT grp, ST_Area(ST_ConvexHull(ST_Collect(pt))), count(*) FROM hp_srid WHERE grp='nonfinite_zero' GROUP BY grp", "CUGEO_GEOMETRY_CUDF_MIXED_SRID", false, "sfi", 0, nullptr, "CUGEO_GEOMETRY_CUDF_MIXED_SRID", nullptr},
  {"rr_mapped_covers_pairs", "SELECT a.id, b.id FROM (SELECT id, geom FROM pp_bldg WHERE id IN (7,5,11)) a JOIN (SELECT -id AS id, geom FROM pp_bldg WHERE id IN (7,5,11) ORDER BY -id) b ON ST_Covers(a.geom, b.geom)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 3, k_parity_rr_mapped_covers_pairs_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
  {"rr_mapped_coveredby_pairs", "SELECT a.id, b.id FROM (SELECT id, geom FROM pp_bldg WHERE id IN (7,5,11)) a JOIN (SELECT -id AS id, geom FROM pp_bldg WHERE id IN (7,5,11) ORDER BY -id) b ON ST_CoveredBy(a.geom, b.geom)", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "ii", 3, k_parity_rr_mapped_coveredby_pairs_cells, "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr},
};

inline ErrorMessage const kErrorParityMessages[] = {
  {"error_filter_mixed_evaluated", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 0) != (Point, 4326)"},
  {"error_filter_mixed_empty", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 4326) != (Point, 0)"},
  {"error_filter_mixed_negative_precedence", "Tolerance cannot be less than zero\x0a"""},
  {"error_filter_negative_evaluated", "Tolerance cannot be less than zero\x0a"""},
  {"error_filter_negative_emptyonly", "Tolerance cannot be less than zero\x0a"""},
  {"error_join_mixed_negative_precedence", "Tolerance cannot be less than zero\x0a"""},
  {"error_pr_filter_mixed_evaluated", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 4326) != (Polygon, 0)"},
  {"error_pr_filter_mixed_empty", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 4326) != (Polygon, 0)"},
  {"error_pr_filter_mixed_negative_precedence", "Tolerance cannot be less than zero\x0a"""},
  {"error_pr_filter_negative_empty", "Tolerance cannot be less than zero\x0a"""},
  {"pp_dwithin_negative", "Tolerance cannot be less than zero\x0a"""},
  {"pp_dwithin_negative_emptyonly", "Tolerance cannot be less than zero\x0a"""},
  {"pp_dwithin_srid", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 0) != (Polygon, 4326)"},
  {"pp_dwithin_srid_empty", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 0) != (Polygon, 4326)"},
  {"pp_pj_negative", "Tolerance cannot be less than zero\x0a"""},
  {"pp_pj_negative_emptyonly", "Tolerance cannot be less than zero\x0a"""},
  {"pp_pj_srid", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 0) != (Point, 4326)"},
  {"pp_pj_empty_labels_mixed", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 4326) != (Point, 0)"},
  {"pp_pj_empty_labels_negative", "Tolerance cannot be less than zero\x0a"""},
  {"pp_pj_empty_labels_swapped", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 0) != (Point, 4326)"},
  {"pp_pj_empty_labels_zero", "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 4326) != (Point, 0)"},
  {"error_rr_uniform_coveredby_filter", "coveredby: Operation on mixed SRID geometries (Polygon, 4326) != (Polygon, 0)"},
  {"error_rr_uniform_coveredby_join", "coveredby: Operation on mixed SRID geometries (Polygon, 4326) != (Polygon, 0)"},
  {"error_rr_per_value_coveredby_filter", "coveredby: Operation on mixed SRID geometries (Polygon, 4326) != (Polygon, 0)"},
  {"error_rr_per_value_coveredby_join", "coveredby: Operation on mixed SRID geometries (Polygon, 4326) != (Polygon, 0)"},
  {"hull_srid_mixed", "LWGEOM_collect_garray: Operation on mixed SRID geometries Point 3857 != 4326"},
  {"hull_srid_empty_mixed", "LWGEOM_collect_garray: Operation on mixed SRID geometries Point 4326 != 0"},
  {"hull_srid_empty_nonempty", "LWGEOM_collect_garray: Operation on mixed SRID geometries Point 3857 != 4326"},
  {"hull_srid_having", "LWGEOM_collect_garray: Operation on mixed SRID geometries Point 3857 != 4326"},
  {"hull_srid_nonfinite_zero", "LWGEOM_collect_garray: Operation on mixed SRID geometries Point 0 != 4326"},
  {nullptr, nullptr},
};

}  // namespace stage_oracle
