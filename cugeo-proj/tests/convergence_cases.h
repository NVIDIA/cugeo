// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cugeo/proj/convergence.h>
#include <proj.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void convergence_require(int condition, const char *message) {
  if (!condition) { fprintf(stderr, "convergence: %s\n", message); exit(1); }
}

static size_t convergence_cases(unsigned zone, unsigned south, int adversarial,
                                double *lon, double *lat, size_t capacity) {
  size_t count = 0;
#define APPEND(x, y) do { \
  convergence_require(count < capacity, "sample capacity"); \
  lon[2*count+1] = (x); lat[2*count+1] = (y); ++count; \
} while (0)
  const double origin = zone * 6.0 - 183;
  if (!adversarial) {
    for (int j=0; j<=40; ++j) for (int k=-320; k<=320; ++k) {
      const double x=origin+k*.25, y=south?-80+j*2.0:j*2.1;
      if (x>=-180 && x<=180) APPEND(x,y);
    }
    for (int j=-80; j<=84; j+=4) for (int k=-180; k<=180; k+=3)
      APPEND(k,j);
  }
  const double deltas[] = {-180,-100,-90,-81,-80,0,80,81,90,100,180};
  const double latitudes[] = {-80,-1,-1e-5*180/M_PI,-1e-12,-0.0,0.0,
                               1e-12,1e-5*180/M_PI,1,84};
  for (size_t d=0; d<sizeof(deltas)/sizeof(*deltas); ++d) {
    double x=origin+deltas[d];
    if(x < -180) x+=360;
    if(x > 180) x-=360;
    const double longitudes[]={nextafter(x,-INFINITY),x,nextafter(x,INFINITY)};
    for(size_t i=0;i<sizeof(longitudes)/sizeof(*longitudes);++i)
      for(size_t j=0;j<sizeof(latitudes)/sizeof(*latitudes);++j)
        if(longitudes[i]>=-180 && longitudes[i]<=180) APPEND(longitudes[i],latitudes[j]);
  }
  const double xs[]={-180,180,nextafter(-180,-INFINITY),nextafter(180,INFINITY),
                     NAN,INFINITY,-INFINITY,1e300};
  const double ys[]={-80,84,nextafter(-80,-INFINITY),nextafter(84,INFINITY),
                     NAN,INFINITY,-INFINITY,1e300};
  for(size_t i=0;i<sizeof(xs)/sizeof(*xs);++i) { APPEND(xs[i],0); APPEND(origin,ys[i]); }
#undef APPEND
  return count;
}

static unsigned char convergence_oracle(PJ *reference, double lon, double lat,
                                         double *expected) {
  *expected=NAN;
  if(!isfinite(lon)||!isfinite(lat)) return CUGEO_PROJ_ROW_INVALID_INPUT;
  if(lon < -180 || lon>180 || lat < -80 || lat>84) return CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
  proj_errno_reset(reference);
  const PJ_FACTORS factors=proj_factors(reference,proj_coord(lon*M_PI/180,lat*M_PI/180,0,0));
  if(proj_errno(reference)) return CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
  convergence_require(isfinite(factors.meridian_convergence),"finite successful oracle");
  *expected=factors.meridian_convergence*180/M_PI;
  convergence_require(isfinite(*expected),"finite oracle degrees");
  return CUGEO_PROJ_ROW_OK;
}

static double convergence_compare(double actual, unsigned char status,
                                   double expected, unsigned char wanted,
                                   const char *backend, unsigned zone, unsigned south,
                                   double lon, double lat) {
  const double error=fabs(actual-expected);
  if(status!=wanted || (wanted==CUGEO_PROJ_ROW_OK
      ? (!isfinite(expected)||!isfinite(actual)||!(error<=1e-7)) : !isnan(actual))) {
    fprintf(stderr,"%s zone %u south %u lon %.17g lat %.17g: status %u expected %u, answer %.17g expected %.17g error %.17g\n",
            backend,zone,south,lon,lat,status,wanted,actual,expected,error);
    exit(1);
  }
  return wanted==CUGEO_PROJ_ROW_OK?error:0;
}
