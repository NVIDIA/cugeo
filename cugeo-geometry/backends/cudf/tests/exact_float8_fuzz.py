#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The independent oracle sums integer multiples of 2^-1074 and rounds ties to
even. AVG divides the rounded sum by the count; finite overflow is a query error."""
import argparse
import math
import os
import random
import struct
import subprocess
import sys
from array import array

parser = argparse.ArgumentParser()
parser.add_argument("harness")
parser.add_argument("outdir")
parser.add_argument("--rounds", type=int, default=4)
parser.add_argument("--groups", type=int, default=1500)
parser.add_argument("--duplicates", type=int, default=200)
parser.add_argument("--big-rows", type=int, default=0)
parser.add_argument("--seed", type=int, default=20260930)
# Frames of 300 rows (mixed rounds) and of one row (edge cases) cost a few
# host round trips each; --quick uses 2000 and 64 (one-row frames stay
# covered by live_stage_exact_float8_test).
parser.add_argument("--quick", action="store_true")
ARGS = parser.parse_args()
HARNESS, OUT = ARGS.harness, ARGS.outdir
os.makedirs(OUT, exist_ok=True)
TINY = 5e-324
MAX = sys.float_info.max
NAN = float("nan"); INF = float("inf")
SCALE = 1 << 1074

def units(x):
    p, q = x.as_integer_ratio()
    return p * (SCALE // q)

def round_units(n):
    """Nearest-even double of n * 2^-1074; None on overflow."""
    if n == 0:
        return 0.0
    neg = n < 0; m = -n if neg else n
    L = m.bit_length() - 1
    if L <= 52:
        v = math.ldexp(float(m), -1074)
    else:
        s = L - 52; q = m >> s; r = m & ((1 << s) - 1); half = 1 << (s - 1)
        if r > half or (r == half and (q & 1)):
            q += 1
        try:
            v = math.ldexp(float(q), s - 1074)
        except OverflowError:  # fail-open-ok: None is the oracle's value for a magnitude that overflows binary64
            return None
    return -v if neg else v

def oracle(values):
    """values: list of float or None -> (count, sum, avg, overflow)."""
    vals = [v for v in values if v is not None]
    c = len(vals)
    if c == 0:
        return 0, None, None, False
    nan = any(math.isnan(v) for v in vals)
    pinf = any(v == INF for v in vals); ninf = any(v == -INF for v in vals)
    if nan or (pinf and ninf):
        s = NAN
    elif pinf:
        s = INF
    elif ninf:
        s = -INF
    else:
        s = round_units(sum(units(v) for v in vals))
        if s is None:
            return c, None, None, True
    avg = (0.0 if s == 0 else s) / float(c)
    if s == 0 and all(v == 0 and math.copysign(1, v) < 0 for v in vals):
        s = -0.0
    elif s == 0:
        s = 0.0
    return c, s, avg, False

rng = random.Random(ARGS.seed)
def rsign(): return -1.0 if rng.random() < 0.5 else 1.0
def rmant(): return 1.0 + rng.random()
def rdouble(lo, hi): return rsign() * math.ldexp(rmant(), rng.randint(lo, hi))
def rsub(): return rsign() * rng.randint(1, (1 << 52) - 1) * TINY

def g_wide(n): return [rdouble(-1074, 1010) for _ in range(n)]
def g_cancel(n, keep_sub=True):
    xs = [rdouble(-1074, 1010) for _ in range(n)]
    out = xs + [-x for x in xs]
    if keep_sub:
        out += [rsub() for _ in range(rng.randint(0, 3))]
    return out
def g_tie():
    e = rng.randint(-1074 + 60, 960)
    m = rng.randint(1 << 52, (1 << 53) - 1)
    a = math.ldexp(m, e)            # ulp 2^e
    half = math.ldexp(1.0, e - 1)
    parts = [half] if rng.random() < 0.5 else [half / 2, half / 4, half / 8, half / 8]
    sticky = []
    r = rng.random()
    if r < 0.33:
        sticky = [TINY]
    elif r < 0.66:
        sticky = [-TINY]
    vals = [a] + parts + sticky
    if rng.random() < 0.5:
        vals = [-v for v in vals]
    # add a canceling big pair across far bins
    if rng.random() < 0.5:
        b = rdouble(min(e + 60, 1000), 1000)
        vals += [b, -b]
    return vals
def g_carry():
    e = rng.randint(-1074, 900)
    x = math.ldexp((1 << 53) - 1, e)
    vals = [x] * rng.randint(2, 600)
    if rng.random() < 0.5:
        vals += [-math.ldexp(1.0, e)] * rng.randint(1, 50)
    return vals
def g_negzero():
    opts = [-0.0, 0.0, None]
    k = rng.randint(1, 6)
    r = rng.random()
    if r < 0.4:
        return [-0.0] * k + [None] * rng.randint(0, 2)
    return [rng.choice(opts) for _ in range(k)]
def g_nonfinite():
    vals = [rdouble(-100, 100) for _ in range(rng.randint(0, 5))]
    vals += [rng.choice([NAN, INF, -INF, -0.0, MAX, -MAX]) for _ in range(rng.randint(1, 3))]
    return vals
def g_subboundary():
    n2 = math.ldexp(1.0, -1021)
    return rng.choice([
        [n2, TINY], [n2, 3 * TINY], [n2, TINY, TINY], [-n2, -TINY], [-n2, -3 * TINY],
        [math.ldexp(1.0, -1022), -TINY], [math.ldexp(1.0, -1022), -math.ldexp(1.0, -1022)],
        [1.0, -1.0, TINY], [1.0, -1.0, -TINY], [1e300, -1e300, math.ldexp(1.0, -1022) - TINY, TINY],
        [n2 * 2, TINY, TINY, -TINY * 1], [math.ldexp(1.0, -1020), TINY * 2], [math.ldexp(1.0, -1020), TINY * 6],
    ])
def g_nearmax():
    # stays finite in exact sum but partial sums overflow in some orders
    return rng.choice([
        [MAX, MAX, -MAX], [MAX, -MAX, MAX, -MAX, 1.0], [MAX, math.ldexp(1.0, 969)],
        [MAX, math.ldexp(1.0, 970), -TINY], [-MAX, -math.ldexp(1.0, 970), TINY],
        [MAX, math.ldexp(1.0, 969), math.ldexp(1.0, 969), -TINY],
        [MAX, MAX, MAX, -MAX, -MAX, -math.ldexp(1.0, 971)],
        [MAX / 2, MAX / 2, MAX / 4, -MAX / 4 - math.ldexp(1.0, 960)],
    ])
def g_q12(): return [rng.random() * 0.1 for _ in range(5)]
def g_mixnull(): return [rdouble(-30, 30) if rng.random() < 0.7 else None for _ in range(rng.randint(1, 20))]

GENS = [lambda: g_wide(rng.randint(1, 120)), lambda: g_cancel(rng.randint(1, 50)), g_tie, g_carry,
        g_negzero, g_nonfinite, g_subboundary, g_nearmax, g_q12, g_mixnull]

def write_input(path, groups):
    keys, vals, valid = [], [], []
    for k, vs in groups.items():
        for v in vs:
            keys.append(k); vals.append(0.0 if v is None else v); valid.append(0 if v is None else 1)
    n = len(keys)
    with open(path, "wb") as f:
        f.write(struct.pack("<q", n))
        f.write(array("q", keys).tobytes())
        f.write(array("d", vals).tobytes())
        f.write(bytes(valid))
    return n

def run(tag, groups, variants, timeout=3600):
    inp = os.path.join(OUT, tag + ".in"); outp = os.path.join(OUT, tag + ".out")
    n = write_input(inp, groups)
    p = subprocess.run(["timeout", str(timeout), HARNESS, inp, outp] + variants, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"[{tag}] harness rc {p.returncode}: {p.stdout[-2000:]} {p.stderr[-2000:]}")
        return False
    raw = open(outp, "rb").read(); off = 0
    results = []
    for v in variants:
        status, g = struct.unpack_from("<iq", raw, off); off += 12
        arrs = []
        for dt in ("q", "q", "Q", "Q"):
            arrs.append(array(dt, raw[off:off + 8 * g])); off += 8 * g
        results.append((v, status, arrs))
    exp = {k: oracle(vs) for k, vs in groups.items()}
    want_overflow = any(e[3] for e in exp.values())
    ok = True; bad = 0
    for v, status, (ks, cs, ss, avs) in results:
        if want_overflow:
            if status == 0:
                print(f"[{tag}/{v}] expected overflow error, got ok"); ok = False
            continue
        if status != 0:
            print(f"[{tag}/{v}] unexpected status {status}"); ok = False; continue
        keyless = v.startswith("keyless")
        if keyless:
            allv = [x for vs in groups.values() for x in vs]
            e = oracle(allv); expk = {0: e}
        else:
            expk = exp
        if len(ks) != len(expk):
            print(f"[{tag}/{v}] groups {len(ks)} want {len(expk)}"); ok = False; continue
        for i, k in enumerate(ks):
            c, s, a, _ = expk[int(k)]
            def eq(bits, want):
                if want is None:
                    return int(bits) == 0x7ff4dead0000beef
                got = struct.unpack("<d", struct.pack("<Q", int(bits)))[0]
                if math.isnan(want): return math.isnan(got)
                return struct.pack("<d", got) == struct.pack("<d", want)
            if int(cs[i]) != c or not eq(ss[i], s) or not eq(avs[i], a):
                bad += 1
                if bad <= 10:
                    got_s = struct.unpack("<d", struct.pack("<Q", int(ss[i])))[0]
                    got_a = struct.unpack("<d", struct.pack("<Q", int(avs[i])))[0]
                    print(f"[{tag}/{v}] key {k}: count {cs[i]} sum {got_s!r} avg {got_a!r}; want {c} {s!r} {a!r}")
                ok = False
    print(f"[{tag}] rows {n} groups {len(groups)} variants {len(variants)} overflow_expected {want_overflow}: {'PASS' if ok else 'FAIL'}")
    return ok

allok = True
# 1. main mixed fuzz, several seeds
for round_ in range(ARGS.rounds):
    groups = {}
    key = 0
    for _ in range(ARGS.groups):
        gen = rng.choice(GENS)
        vs = gen()
        rng.shuffle(vs)
        if oracle(vs)[3]:
            continue  # a finite overflow aborts the whole query; covered by the edge cases
        groups[key] = vs; key += 1
    # duplicate multisets in other orders
    for k in list(groups)[:ARGS.duplicates]:
        vs = list(groups[k]); rng.shuffle(vs); groups[key] = vs; key += 1
    allok &= run(f"mixed{round_}", groups,
                 ["one", "chunks:1:20000", "chunks:2:3000", f"chunks:3:{2000 if ARGS.quick else 300}",
                  "partials:5", "presum:3"] if round_ == 0 else
                 ["one", f"chunks:{round_}:8000", "partials:2", "presum:7"])
# 2. single-group edge cases incl. overflow, each alone (overflow aborts whole query)
edge = {
  "ovf_max2": [MAX, MAX], "ovf_halfway": [MAX, math.ldexp(1.0, 970)],
  "noovf_below_halfway": [MAX, math.ldexp(1.0, 970), -TINY],
  "ovf_neg": [-MAX, -math.ldexp(1.0, 970)], "noovf_neg_below": [-MAX, -math.ldexp(1.0, 970), TINY],
  "cancel_to_max": [MAX, MAX, MAX, -MAX, -MAX], "ovf_many": [MAX / 3] * 4,
  "ovf_cancel_ok": [MAX] * 5 + [-MAX] * 4,
  "sub_only": [TINY] * 7 + [-TINY] * 3, "neg_tiny": [-TINY], "neg_word": [-math.ldexp(1.0, -1042)],
  "ninf_ovf": [MAX, MAX, -INF], "nan_ovf": [MAX, MAX, NAN],
  "all_negzero": [-0.0, -0.0], "negzero_null": [-0.0, None], "only_null": [None, None],
  "cancel_negzero": [1.0, -1.0, -0.0], "top_bin_carry": [MAX] * 1000 + [-MAX] * 1000 + [math.ldexp(1.0, 1000)],
}
for name, vs in edge.items():
    groups = {1: vs}
    allok &= run("edge_" + name, groups, ["one", f"chunks:5:{64 if ARGS.quick else 1}", "partials:1", "presum:1", "keyless:3"])
# 3. large: compaction mid-stream with adversarial groups
if ARGS.big_rows > 0:
    groups = {}
    key = 0
    target = ARGS.big_rows
    total = 0
    safe = [g for g in GENS if g not in (g_nearmax,)]
    while total < target:
        gen = rng.choice(safe)
        vs = gen(); rng.shuffle(vs)
        if oracle(vs)[3]:
            continue
        groups[key] = vs; key += 1; total += len(vs)
    allok &= run("big", groups, ["chunks:11:400000", "chunks:12:2000000", "one"], timeout=7200)
print("ALL PASS" if allok else "SOME FAIL")
sys.exit(0 if allok else 1)
