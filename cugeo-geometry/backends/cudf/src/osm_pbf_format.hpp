// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "osm_pbf_wire.cuh"
#include <vector>
namespace cugeo::geometry::cudf::detail::osm_pbf {
enum class Layer : unsigned { points, lines, multilinestrings, multipolygons, other_relations };
#ifdef __CUDACC__
#define OSM_SCHEMA_HD __host__ __device__
#else
#define OSM_SCHEMA_HD
#endif
OSM_SCHEMA_HD inline char const* field_name(Layer layer,unsigned i) {
  if(layer==Layer::points){char const* names[]={"osm_id","name","barrier","highway","ref","address","is_in","place","man_made","other_tags"};return names[i];}
  if(layer==Layer::lines){char const* names[]={"osm_id","name","highway","waterway","aerialway","barrier","man_made","railway","z_order","other_tags"};return names[i];}
  if(layer==Layer::multipolygons){char const* names[]={"osm_id","osm_way_id","name","type","aeroway","amenity","admin_level","barrier","boundary","building","craft","geological","historic","land_area","landuse","leisure","man_made","military","natural","office","place","shop","sport","tourism","other_tags"};return names[i];}
  char const* names[]={"osm_id","name","type","other_tags"};return names[i];
}
OSM_SCHEMA_HD inline unsigned field_count(Layer layer){return layer==Layer::multipolygons?25:layer==Layer::points||layer==Layer::lines?10:4;}
#undef OSM_SCHEMA_HD
struct Blob { u64 input{}, input_size{}, output{}, output_size{}; bool compressed{}, header{}; };
struct Catalog { std::vector<Blob> blobs; u64 file_bytes{}, expanded_bytes{}; };
Catalog catalog(int fd);
void header(Span bytes);
std::vector<char const*> fields(Layer layer);
}
