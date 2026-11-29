// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>

__device__ inline void rpc00b_terms(double longitude, double latitude, double height,
                             double *terms) {
  const double longitude2 = longitude * longitude;
  const double latitude2 = latitude * latitude;
  const double height2 = height * height;
  terms[0] = 1.0;
  terms[1] = longitude;
  terms[2] = latitude;
  terms[3] = height;
  terms[4] = longitude * latitude;
  terms[5] = longitude * height;
  terms[6] = latitude * height;
  terms[7] = longitude2;
  terms[8] = latitude2;
  terms[9] = height2;
  terms[10] = longitude * latitude * height;
  terms[11] = longitude2 * longitude;
  terms[12] = longitude * latitude2;
  terms[13] = longitude * height2;
  terms[14] = longitude2 * latitude;
  terms[15] = latitude2 * latitude;
  terms[16] = latitude * height2;
  terms[17] = longitude2 * height;
  terms[18] = latitude2 * height;
  terms[19] = height2 * height;
}

__device__ inline double dot20(const double *terms, const double *coefficients) {
  double result = 0.0;
#pragma unroll
  for (unsigned index = 0; index < 20; ++index)
    result += terms[index] * coefficients[index];
  return result;
}

__device__ inline double cugeo_rpc_longitude_delta(double longitude, double offset) {
  double delta = longitude - offset;
  if (delta < -270.) delta += 360.;
  else if (delta > 270.) delta -= 360.;
  return delta;
}

__device__ inline bool cugeo_rpc_evaluate_centers(const double *rpc, const double *correction, double longitude,
    double latitude, double height, double &sample, double &line, double &raw_sample, double &raw_line) {
  if (!isfinite(longitude) || !isfinite(latitude) || !isfinite(height)) return false;
  double delta = cugeo_rpc_longitude_delta(longitude, rpc[5]);
  double terms[20];
  rpc00b_terms(delta/rpc[10], (latitude-rpc[4])/rpc[9], (height-rpc[6])/rpc[11], terms);
  const double ld = dot20(terms, rpc+32), sd = dot20(terms, rpc+72);
  if (ld == 0. || sd == 0. || !isfinite(ld) || !isfinite(sd)) return false;
  raw_line = dot20(terms, rpc+12)/ld * rpc[7] + rpc[2];
  raw_sample = dot20(terms, rpc+52)/sd * rpc[8] + rpc[3];
  if (!isfinite(raw_line) || !isfinite(raw_sample)) return false;
  if (correction[0] == 0. && correction[1] == 1. && correction[2] == 0. &&
      correction[3] == 0. && correction[4] == 0. && correction[5] == 1.) {
    line = raw_line + 0.5;
    sample = raw_sample + 0.5;
  } else {
    line = correction[0] + correction[1]*raw_line + correction[2]*raw_sample + 0.5;
    sample = correction[3] + correction[4]*raw_line + correction[5]*raw_sample + 0.5;
  }
  return isfinite(sample) && isfinite(line);
}

__device__ inline bool cugeo_rpc_evaluate(const double *rpc, const double *correction, double longitude,
    double latitude, double height, double &sample, double &line) {
  double raw_sample, raw_line;
  return cugeo_rpc_evaluate_centers(rpc,correction,longitude,latitude,height,sample,line,raw_sample,raw_line);
}
