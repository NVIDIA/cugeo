// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "cuda/rpc_uncertainty_math.h"

unsigned cugeo_raster_uncertainty_stencil_impl(double x, double y, double step,
                                              const double *longitude) {
  return ru_stencil_degenerate(x, y, step, longitude);
}

unsigned cugeo_raster_uncertainty_host_impl(const double *g, const double *a,
                                            const double *correction, const double *q,
                                            unsigned known, double *c, unsigned *cause) {
  return ru_propagate(g, a, correction, q, known, c, cause);
}
