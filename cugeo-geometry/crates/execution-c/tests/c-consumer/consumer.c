// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/fragment.h>
#include <cugeo/geometry/function.h>
#include <stdio.h>

int main(void) {
  CuGeoGeometryFragmentField points[] = {
      {1, CUGEO_GEOMETRY_FIELD_INT64, 0, CUGEO_GEOMETRY_FAMILY_NONE, CUGEO_GEOMETRY_ASSURANCE_MISSING},
      {2, CUGEO_GEOMETRY_FIELD_GEOMETRY, 1, (1u << (CUGEO_GEOMETRY_FAMILY_POINT - 1)), CUGEO_GEOMETRY_ASSURANCE_VALID},
      {808, CUGEO_GEOMETRY_FIELD_GEOMETRY, 1,
       (1u << (CUGEO_GEOMETRY_FAMILY_POINT - 1)) | (1u << (CUGEO_GEOMETRY_FAMILY_POLYGON - 1)),
       CUGEO_GEOMETRY_ASSURANCE_MISSING}};
  CuGeoGeometryFragmentField regions[] = {
      {3, CUGEO_GEOMETRY_FIELD_INT64, 0, CUGEO_GEOMETRY_FAMILY_NONE, CUGEO_GEOMETRY_ASSURANCE_MISSING},
      {4, CUGEO_GEOMETRY_FIELD_GEOMETRY, 1, (1u << (CUGEO_GEOMETRY_FAMILY_POLYGON - 1)), CUGEO_GEOMETRY_ASSURANCE_VALID}};
  CuGeoGeometryProjection projections[] = {{0, 2}, {1, 0}, {0, 2}};
  CuGeoGeometryFragmentRequest request = {
      sizeof(CuGeoGeometryFragmentRequest), {{points, 3, 1}, {regions, 2, 1}},
      CUGEO_GEOMETRY_PREDICATE_WITHIN, CUGEO_GEOMETRY_JOIN_INNER, CUGEO_GEOMETRY_PROFILE_POSTGIS, projections, 3};
#ifdef CONSUMER_CALLS_LIBRARY
  CuGeoGeometryFragmentDiagnostic diagnostic = {sizeof(CuGeoGeometryFragmentDiagnostic), 0, 0, {0}, {0}};
  CuGeoGeometryCompiledFragment* fragment = NULL;
  if (cugeo_geometry_fragment_compile(NULL, &fragment, &diagnostic) != CUGEO_GEOMETRY_FRAGMENT_INVALID_ARGUMENT ||
      fragment != NULL) {
    fprintf(stderr, "a NULL request compiled\n");
    return 1;
  }
  request.join_kind = CUGEO_GEOMETRY_JOIN_LEFT;
  if (cugeo_geometry_fragment_compile(&request, &fragment, &diagnostic) != CUGEO_GEOMETRY_FRAGMENT_MISSING_CAPABILITY ||
      diagnostic.layer != CUGEO_GEOMETRY_FRAGMENT_LAYER_SELECT || fragment != NULL) {
    fprintf(stderr, "a left join compiled: status %d\n", diagnostic.status);
    return 1;
  }
  request.join_kind = CUGEO_GEOMETRY_JOIN_INNER;
  if (cugeo_geometry_fragment_compile(&request, &fragment, &diagnostic) != CUGEO_GEOMETRY_FRAGMENT_SUCCESS) {
    fprintf(stderr, "compile: %s: %s\n", diagnostic.subject, diagnostic.reason);
    return 1;
  }
  CuGeoGeometryFragmentRecipe recipe;
  int32_t rc = cugeo_geometry_fragment_recipe(fragment, &recipe);
  cugeo_geometry_fragment_release(fragment);
  if (rc != CUGEO_GEOMETRY_FRAGMENT_SUCCESS || recipe.operation != CUGEO_GEOMETRY_PREDICATE_WITHIN ||
      recipe.join_kind != CUGEO_GEOMETRY_JOIN_INNER ||
      recipe.projection_count != 3) {
    fprintf(stderr, "recipe rc %d operation %u projections %u\n", rc,
            recipe.operation, recipe.projection_count);
    return 1;
  }
  printf("recipe op=%u order=%u point_input=%u profile=%u channels=%u,%u "
         "assurance=%u,%u projections=%u\n",
         recipe.operation, recipe.operand_order, recipe.point_input, recipe.profile,
         recipe.geometry_channels[0], recipe.geometry_channels[1], recipe.assurance[0],
         recipe.assurance[1], recipe.projection_count);
#else
  printf("request struct_size=%u fields=%u,%u\n", request.struct_size,
         request.inputs[0].count, request.inputs[1].count);
#endif
  return 0;
}
