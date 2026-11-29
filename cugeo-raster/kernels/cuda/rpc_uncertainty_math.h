// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <float.h>
#include <math.h>
#include <stdint.h>

#ifdef __CUDACC__
#define RU_HD __host__ __device__
#else
#define RU_HD
#endif

RU_HD static inline unsigned ru_stencil_degenerate(double x, double y, double step,
                                                    const double *chart) {
  if ((y == 0. && x - step <= 0. && x + step >= 0.) ||
      (x == 0. && y - step <= 0. && y + step >= 0.))
    return 1;
  if (chart)
    for (unsigned axis = 0; axis < 3; ++axis)
      if (fabs(chart[1 + 2 * axis] - chart[2 + 2 * axis]) > 180.)
        return 1;
  return 0;
}

typedef struct {
  double v[64];
  unsigned n;
  int failed;
} ru_expansion;

RU_HD static inline ru_expansion ru_scalar(double x) {
  ru_expansion r;
  r.n = 0;
  r.failed = !isfinite(x);
  if (x != 0.)
    r.v[r.n++] = x;
  return r;
}
RU_HD static inline void ru_grow(ru_expansion *a, double x) {
  unsigned n = 0;
  for (unsigned i = 0; i < a->n; ++i) {
    double y = a->v[i], s = x + y, b = s - x;
    double e = (x - (s - b)) + (y - b);
    if (!isfinite(s) || !isfinite(e)) {
      a->failed = 1;
      return;
    }
    if (e != 0.)
      a->v[n++] = e;
    x = s;
  }
  if (x != 0.) {
    if (n == 64) {
      a->failed = 1;
      return;
    }
    a->v[n++] = x;
  }
  a->n = n;
}
RU_HD static inline int ru_least_bit(double x) {
  union {
    double d;
    uint64_t u;
  } bits;
  bits.d = x;
  uint64_t m = bits.u & UINT64_C(0xfffffffffffff);
  int e = (int)((bits.u >> 52) & 2047);
  if (e)
    m |= UINT64_C(0x10000000000000);
  int p = (e ? e - 1023 - 52 : -1074);
  while (!(m & 1)) {
    m >>= 1;
    ++p;
  }
  return p;
}
RU_HD static inline ru_expansion ru_times(ru_expansion a, double b) {
  ru_expansion r = ru_scalar(0.);
  r.failed = a.failed || !isfinite(b);
  if (b == 0.)
    return r;
  for (unsigned i = 0; i < a.n && !r.failed; ++i) {
    double x = a.v[i];
    if (ru_least_bit(x) + ru_least_bit(b) < -1074) {
      r.failed = 1;
      break;
    }
    double p = x * b, e = fma(x, b, -p);
    if (!isfinite(p) || !isfinite(e)) {
      r.failed = 1;
      break;
    }
    ru_grow(&r, e);
    ru_grow(&r, p);
  }
  return r;
}
RU_HD static inline ru_expansion ru_add(ru_expansion a, ru_expansion b,
                                        int sign) {
  a.failed |= b.failed;
  for (unsigned i = 0; i < b.n && !a.failed; ++i)
    ru_grow(&a, sign * b.v[i]);
  return a;
}
RU_HD static inline ru_expansion ru_mul(ru_expansion a, ru_expansion b) {
  ru_expansion r = ru_scalar(0.);
  r.failed = a.failed || b.failed;
  for (unsigned i = 0; i < b.n && !r.failed; ++i)
    r = ru_add(r, ru_times(a, b.v[i]), 1);
  return r;
}
RU_HD static inline int ru_sign(ru_expansion a) {
  return a.n ? (a.v[a.n - 1] > 0. ? 1 : -1) : 0;
}
RU_HD static inline double ru_round(ru_expansion a) {
  double x = 0.;
  for (unsigned i = 0; i < a.n; ++i)
    x += a.v[i];
  return x;
}
RU_HD static inline ru_expansion ru_scale(ru_expansion a, int e) {
  for (unsigned i = 0; i < a.n; ++i) {
    double x = scalbn(a.v[i], e);
    if (!isfinite(x) || scalbn(x, -e) != a.v[i])
      a.failed = 1;
    a.v[i] = x;
  }
  return a;
}

/* Symmetric PSD iff all principal minors are nonnegative. Each completed
 * determinant is an exact sum of products of the supplied binary64 values.
 * Capacity, overflow or an unrepresentable product residual is uncertified. */
RU_HD static inline unsigned ru_psd(const double *q, unsigned n) {
  double a[36];
  int exponent[6], unresolved = 0;
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) {
      double x = q[i * n + j];
      if (!isfinite(x) || x != q[j * n + i] || (i == j && x < 0.))
        return 2;
    }
  for (unsigned i = 0; i < n; ++i) {
    exponent[i] = 0;
    if (q[i * n + i] == 0.) {
      for (unsigned j = 0; j < n; ++j)
        if (q[i * n + j] != 0.)
          return 2;
    } else {
      frexp(q[i * n + i], exponent + i);
      exponent[i] /= 2;
    }
  }
  for (unsigned i = 0; i < n; ++i)
    for (unsigned j = 0; j < n; ++j) {
      int scale = exponent[i] + exponent[j];
      a[i * n + j] = scalbn(q[i * n + j], -scale);
      if (scalbn(a[i * n + j], scale) != q[i * n + j])
        return 4;
    }
  for (unsigned mask = 1; mask < (1u << n); ++mask) {
    unsigned indexes[6], p[6], k = 0;
    for (unsigned i = 0; i < n; ++i)
      if (mask & (1u << i)) {
        indexes[k] = i;
        p[k] = k;
        ++k;
      }
    ru_expansion determinant = ru_scalar(0.);
    for (;;) {
      unsigned inversions = 0;
      for (unsigned i = 0; i < k; ++i)
        for (unsigned j = i + 1; j < k; ++j)
          inversions += p[i] > p[j];
      int zero = 0;
      for (unsigned i = 0; i < k; ++i)
        zero |= a[indexes[i] * n + indexes[p[i]]] == 0.;
      ru_expansion term = ru_scalar(zero ? 0. : (inversions & 1) ? -1. : 1.);
      if (!zero)
        for (unsigned i = 0; i < k; ++i)
          term = ru_times(term, a[indexes[i] * n + indexes[p[i]]]);
      determinant = ru_add(determinant, term, 1);
      int i = (int)k - 2;
      while (i >= 0 && p[i] >= p[i + 1])
        --i;
      if (i < 0)
        break;
      unsigned j = k - 1;
      while (p[j] <= p[i])
        --j;
      unsigned t = p[i];
      p[i] = p[j];
      p[j] = t;
      for (unsigned l = (unsigned)i + 1, r = k - 1; l < r; ++l, --r) {
        t = p[l];
        p[l] = p[r];
        p[r] = t;
      }
    }
    if (determinant.failed)
      unresolved = 1;
    else if (ru_sign(determinant) < 0)
      return 2;
  }
  return unresolved ? 4 : 0;
}

RU_HD static inline double ru_div_scaled(double x, double d, int scale) {
  int xe = 0, de = 0;
  double xm = frexp(x, &xe), dm = frexp(d, &de);
  return scalbn(xm / dm, xe - de - scale);
}
RU_HD static inline unsigned ru_inverse_horizontal(const double *g,
                                                   double *inverse) {
  double a[4] = {g[0], g[1], g[3], g[4]};
  int e[2];
  for (unsigned i = 0; i < 2; ++i) {
    double m = fmax(fabs(a[2 * i]), fabs(a[2 * i + 1]));
    if (m == 0.)
      return 3;
    frexp(m, e + i);
    for (unsigned j = 0; j < 2; ++j) {
      double x = scalbn(a[2 * i + j], -e[i]);
      if (scalbn(x, e[i]) != a[2 * i + j])
        return 4;
      a[2 * i + j] = x;
    }
  }
  ru_expansion determinant = ru_add(ru_times(ru_scalar(a[0]), a[3]),
                                    ru_times(ru_scalar(a[1]), a[2]), -1);
  if (determinant.failed)
    return 4;
  if (!ru_sign(determinant))
    return 3;
  if (!inverse)
    return 0;
  double d = ru_round(determinant);
  if (d == 0.)
    return 4;
  inverse[0] = ru_div_scaled(a[3], d, e[0]);
  inverse[1] = ru_div_scaled(-a[1], d, e[1]);
  inverse[2] = ru_div_scaled(-a[2], d, e[0]);
  inverse[3] = ru_div_scaled(a[0], d, e[1]);
  for (unsigned i = 0; i < 4; ++i)
    if (!isfinite(inverse[i]))
      return 4;
  return 0;
}

/* For normalized eigenvalues t<=1, survival is the mean of exp(-r²/2q)
 * over a quadrant, q=cos²(theta)+t*sin²(theta). For r>=LE90/sigma_max,
 * |f''|<=8, so composite midpoint error is <=pi²/(12*N²).
 * The bracket accounts for this bound and native binary64 summation error. */
RU_HD static inline unsigned ru_ce90(double t, double *result) {
  const double pi = 3.14159265358979323846264338327950288;
  double lo = 1.6448536269514722, hi = 2.145966026289347;
  if (t == 0.) {
    *result = lo;
    return 0;
  }
  if (t == 1.) {
    *result = hi;
    return 0;
  }
  unsigned n = 128;
  for (unsigned iteration = 0; iteration < 128; ++iteration) {
    if (hi - lo <= 1e-7 * lo) {
      *result = (hi + lo) * .5;
      return 0;
    }
    double r = (lo + hi) * .5, survival = 0.;
    for (unsigned i = 0; i < n; ++i) {
      double c = cos((i + .5) * (pi * .5 / n));
      double q = t + (1. - t) * c * c;
      survival += exp(-r * r / (2. * q));
    }
    survival /= n;
    double error = pi * pi / (12. * n * n) + (n + 32.) * DBL_EPSILON;
    if (survival - error > .1)
      lo = r;
    else if (survival + error < .1)
      hi = r;
    else if (n < 65536)
      n *= 2;
    else {
      /* Half the angles have q>=1/2. On the whole radius bracket,
       * |S'| >= 2.145967*exp(-2.145967^2) > 1/64. */
      double distance = nextafter(64. * (fabs(survival - .1) + error), HUGE_VAL);
      if (2. * distance <= 1e-7 * (r - distance)) {
        *result = r;
        return 0;
      }
      return 4;
    }
  }
  return 4;
}

/* q: independent correction 6x6, mensuration 2x2, Up variance (41 doubles).
 * g: corrected sample/line rows, ENU columns. a: same rows, six parameters.
 * c: ENU row-major covariance followed by LE90, circular CE90 (metres). */
RU_HD static inline unsigned ru_propagate(const double *g, const double *a,
                                          const double *correction,
                                          const double *q, unsigned known,
                                          double *c, unsigned *cause) {
  if (known & ~7u) {
    *cause = 6;
    return 2;
  }
  unsigned validation = 0;
  for (unsigned block = 0; block < 3; ++block)
    if (known & (1u << block)) {
      unsigned s = ru_psd(q + (block == 0   ? 0
                               : block == 1 ? 36
                                            : 40),
                          block == 0   ? 6
                          : block == 1 ? 2
                                       : 1);
      if (s == 2) {
        *cause = 6;
        return 2;
      }
      if (s)
        validation = s;
    }
  if (validation) {
    *cause = 1;
    return validation;
  }
  if (known != 7) {
    *cause = 8;
    return 1;
  }
  double correction_rows[6] = {correction[4], correction[5], 0.,
                               correction[1], correction[2], 0.};
  unsigned rank = ru_inverse_horizontal(correction_rows, 0);
  if (rank) {
    *cause = rank == 3 ? 7 : 2;
    return rank;
  }
  double inverse[4];
  unsigned s = ru_inverse_horizontal(g, inverse);
  if (s) {
    *cause = s == 3 ? 7 : 2;
    return s;
  }
  double h[9] = {inverse[0], inverse[1], -inverse[0] * g[2] - inverse[1] * g[5],
                 inverse[2], inverse[3], -inverse[2] * g[2] - inverse[3] * g[5],
                 0.,         0.,         1.};
  double j[27];
  for (unsigned i = 0; i < 3; ++i) {
    for (unsigned k = 0; k < 6; ++k)
      j[i * 9 + k] = h[i * 3] * a[k] + h[i * 3 + 1] * a[6 + k];
    j[i * 9 + 6] = h[i * 3];
    j[i * 9 + 7] = h[i * 3 + 1];
    j[i * 9 + 8] = h[i * 3 + 2];
  }
  for (unsigned i = 0; i < 27; ++i)
    if (!isfinite(j[i])) {
      *cause = 2;
      return 4;
    }
  ru_expansion covariance[6];
  unsigned pair = 0;
  for (unsigned i = 0; i < 3; ++i)
    for (unsigned l = i; l < 3; ++l) {
      ru_expansion v = ru_scalar(0.);
      for (unsigned k = 0; k < 9; ++k)
        for (unsigned m = 0; m < 9; ++m) {
          double noise = k < 6 && m < 6 ? q[k * 6 + m]
                         : k >= 6 && k < 8 && m >= 6 && m < 8
                             ? q[36 + (k - 6) * 2 + m - 6]
                         : k == 8 && m == 8 ? q[40]
                                            : 0.;
          ru_expansion term =
              ru_times(ru_times(ru_scalar(j[i * 9 + k]), noise), j[l * 9 + m]);
          v = ru_add(v, term, 1);
        }
      if (v.failed) {
        *cause = 1;
        return 4;
      }
      covariance[pair++] = v;
      c[i * 3 + l] = c[l * 3 + i] = ru_round(v);
      if (!isfinite(c[i * 3 + l])) {
        *cause = 1;
        return 4;
      }
    }
  c[9] = 1.6448536269514722 * sqrt(c[8]);
  double scale = fmax(c[0], c[4]);
  if (scale == 0.) {
    c[10] = 0.;
    return 0;
  }
  int e;
  frexp(scale, &e);
  ru_expansion x = ru_scale(covariance[0], -e), y = ru_scale(covariance[3], -e),
               xy = ru_scale(covariance[1], -e);
  ru_expansion determinant = ru_add(ru_mul(x, y), ru_mul(xy, xy), -1);
  if (x.failed || y.failed || xy.failed || determinant.failed ||
      ru_sign(determinant) < 0) {
    *cause = 3;
    return 4;
  }
  double xx = ru_round(x), yy = ru_round(y), cross = ru_round(xy);
  double big = (xx + yy) * .5 + hypot((xx - yy) * .5, cross),
         small = ru_round(determinant) / big;
  if (!isfinite(small) || small < 0.) {
    *cause = 3;
    return 4;
  }
  /* Certified PSD eigenvalues are ordered; rounding det/big can reverse
   * their order at isotropy without changing the covariance. */
  double ratio = fmin(small, big) / big, radius;
  s = ru_ce90(ratio, &radius);
  if (s) {
    *cause = 3;
    return s;
  }
  int half = e / 2;
  c[10] = radius * scalbn(sqrt(scalbn(big, e - 2 * half)), half);
  if (!isfinite(c[9]) || !isfinite(c[10])) {
    *cause = 3;
    return 4;
  }
  return 0;
}
