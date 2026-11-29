#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR/<id>.out.

Method:
  1. Drop low "floor" readings logged while the machine is inactive:
     split the values at the largest log-gap; the low side is floor only
     when it is far below the working level AND its time structure cannot
     be a real level change (interleaved readings, or a side too short to
     be a confirmed change).
  2. Drop isolated sensor glitches (two-sided median filter, log space).
  3. Rules A/B: <15 active readings, or active span <14 days
     -> insufficient_data.
  4. Changepoint scans with prefix sums: best step (flat->flat, log
     space) and best rise (flat->linear, raw space, since rises are
     linear in amplitude). A spike is a bump that later returns to
     baseline.
  5. Rule C: a clear upward departure confined to the last 2-5 readings,
     less than 7 days old, is insufficient_data, not a change.
  6. Otherwise no_change.
Standard library only.
"""

import json
import math
import os

LN = math.log


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def percentile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    i = (len(s) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    f = i - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def detect_active(t, v):
    """Return indices of active (non-floor) readings.

    Split the log-values with 1-D 2-means; the low side is floor only
    when it is far below the working level AND its time structure cannot
    be a real level change (interleaved readings, or a side too short to
    be a confirmed change).
    """
    n = len(t)
    ly = sorted(LN(x) for x in v)
    # prefix sums of sorted log values for O(1) half means
    P = [0.0] * (n + 1)
    for i in range(n):
        P[i + 1] = P[i] + ly[i]
    lo_c = ly[0]
    hi_c = ly[n - 1]
    split = n // 2
    for _ in range(30):
        mid = 0.5 * (lo_c + hi_c)
        # first index with ly >= mid
        a, b = 0, n
        while a < b:
            m = (a + b) // 2
            if ly[m] < mid:
                a = m + 1
            else:
                b = m
        ns = a
        if ns <= 0 or ns >= n:
            break
        nlo = P[ns] / ns
        nhi = (P[n] - P[ns]) / (n - ns)
        if abs(nlo - lo_c) < 1e-12 and abs(nhi - hi_c) < 1e-12:
            split = ns
            break
        lo_c, hi_c, split = nlo, nhi, ns
    if split <= 0 or split >= n:
        return list(range(n))
    thr = math.exp(0.5 * (lo_c + hi_c))
    low_idx = set(i for i in range(n) if v[i] < thr)
    high_idx = set(i for i in range(n) if v[i] >= thr)
    if len(low_idx) < 3 or len(high_idx) < 3:
        return list(range(n))
    low_med = median([v[i] for i in low_idx])
    high_med = median([v[i] for i in high_idx])
    if low_med <= 0 or high_med / low_med < 2.5:
        return list(range(n))

    # Time structure of the low/high classes (in time order).
    cls = ["L" if i in low_idx else "H" for i in range(n)]
    trans = sum(1 for a, b in zip(cls, cls[1:]) if a != b)
    low_t = [t[i] for i in range(n) if cls[i] == "L"]
    high_t = [t[i] for i in range(n) if cls[i] == "H"]

    def span(xs):
        return (max(xs) - min(xs)) if xs else 0.0

    # Interleaved low readings cannot be a level change: they are floor.
    if trans >= 3:
        return sorted(high_idx)
    # One transition: step-like. Two transitions: bump-like.
    # It is a real level structure only if the sides could be a confirmed
    # change (pre >=6 readings spanning >=10d, post >=7 spanning >=14d),
    # or a spike (bump >=3 readings over >=2d with >=7 readings over
    # >=14d after it). Otherwise the low side is a floor block.
    if trans == 1:
        # find the split point
        k = next(i for i in range(1, n) if cls[i] != cls[0])
        first, second = cls[0], cls[1]
        c1 = [t[i] for i in range(k)]
        c2 = [t[i] for i in range(k, n)]
        if len(c1) >= 6 and span(c1) >= 10.0 and len(c2) >= 7 \
                and span(c2) >= 14.0:
            return list(range(n))  # real level structure, not floor
        return sorted(high_idx)
    if trans == 2:
        # middle block class
        mid = cls[next(i for i in range(1, n) if cls[i] != cls[0])]
        if mid == "H":
            # low - high - low: a high bump between low readings (spike?)
            bump_t = [t[i] for i in range(n) if cls[i] == "H"]
            after_t = [t[i] for i in range(n)
                       if cls[i] == "L" and t[i] > max(bump_t)]
            if len(bump_t) >= 3 and span(bump_t) >= 2.0 \
                    and len(after_t) >= 7 and span(after_t) >= 14.0:
                return list(range(n))  # spike structure, not floor
            return sorted(high_idx)
        # high - low - high: low block in the middle = inactive floor block
        return sorted(high_idx)
    return sorted(high_idx)


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None

    # ---- 1. floor / active separation ------------------------------------
    act = detect_active(t, v)
    ta = [t[i] for i in act]
    va = [v[i] for i in act]
    ya = [LN(x) for x in va]

    # ---- rules A / B (glitches still count as active readings) -----------
    if len(act) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- 2. glitch removal (two-sided median filter on log values) ------
    # 3-point medians inlined as sum-min-max (no sort per reading).
    m = len(ya)
    keep = [True] * m
    ln2 = LN(2.0)
    ln3 = LN(3.0)
    for i in range(m):
        yi = ya[i]
        if i >= 3:
            a, b, c = ya[i - 3], ya[i - 2], ya[i - 1]
            mp = a + b + c - min(a, b, c) - max(a, b, c)
            has_prev = True
        elif i >= 2:
            mp = 0.5 * (ya[i - 2] + ya[i - 1])
            has_prev = True
        else:
            has_prev = False
        if i + 3 < m:
            a, b, c = ya[i + 1], ya[i + 2], ya[i + 3]
            mn = a + b + c - min(a, b, c) - max(a, b, c)
            has_next = True
        elif i + 2 < m:
            mn = 0.5 * (ya[i + 1] + ya[i + 2])
            has_next = True
        else:
            has_next = False
        if has_prev and has_next:
            if abs(yi - mp) > ln2 and abs(yi - mn) > ln2:
                keep[i] = False
        elif has_prev:
            if abs(yi - mp) > ln3:
                keep[i] = False
        elif has_next:
            if abs(yi - mn) > ln3:
                keep[i] = False
    tc = [ta[i] for i in range(m) if keep[i]]
    vc = [va[i] for i in range(m) if keep[i]]
    yc = [ya[i] for i in range(m) if keep[i]]
    nc = len(tc)
    if nc < 15 or tc[-1] - tc[0] < 14.0:
        return "insufficient_data", None

    # ---- prefix sums (log space y, raw space v) for O(1) segment fits ---
    def prefixes(vals):
        S1 = [0.0] * (nc + 1)
        S2 = [0.0] * (nc + 1)
        S3 = [0.0] * (nc + 1)
        S4 = [0.0] * (nc + 1)
        S5 = [0.0] * (nc + 1)
        for i in range(nc):
            ti, yi = tc[i], vals[i]
            S1[i + 1] = S1[i] + yi
            S2[i + 1] = S2[i] + ti
            S3[i + 1] = S3[i] + ti * ti
            S4[i + 1] = S4[i] + ti * yi
            S5[i + 1] = S5[i] + yi * yi
        return S1, S2, S3, S4, S5

    Ly = prefixes(yc)
    Rv = prefixes(vc)

    def make_funcs(P):
        S1, S2, S3, S4, S5 = P

        def sse_const(a, b):
            cnt = b - a
            if cnt <= 0:
                return 0.0
            s = S1[b] - S1[a]
            return (S5[b] - S5[a]) - s * s / cnt

        def sse_line(a, b):
            cnt = b - a
            if cnt < 2:
                return 0.0
            st = S2[b] - S2[a]
            stt = S3[b] - S3[a]
            sty = S4[b] - S4[a]
            sy = S1[b] - S1[a]
            syy = S5[b] - S5[a]
            den = cnt * stt - st * st
            if abs(den) < 1e-12:
                return syy - sy * sy / cnt
            slope = (cnt * sty - st * sy) / den
            icept = (sy - slope * st) / cnt
            return (syy - 2.0 * icept * sy - 2.0 * slope * sty
                    + cnt * icept * icept + 2.0 * icept * slope * st
                    + slope * slope * stt)

        def seg_mean(a, b):
            cnt = b - a
            return (S1[b] - S1[a]) / cnt if cnt > 0 else 0.0

        def line_at(a, b, tt):
            cnt = b - a
            st = S2[b] - S2[a]
            stt = S3[b] - S3[a]
            sty = S4[b] - S4[a]
            sy = S1[b] - S1[a]
            den = cnt * stt - st * st
            if cnt < 2 or abs(den) < 1e-12:
                return (sy / cnt if cnt else 0.0), 0.0
            slope = (cnt * sty - st * sy) / den
            icept = (sy - slope * st) / cnt
            return icept + slope * tt, slope

        return sse_const, sse_line, seg_mean, line_at

    l_const, l_line, l_mean, l_at = make_funcs(Ly)

    total_sse = l_const(0, nc)
    diffs = [abs(yc[i + 1] - yc[i]) for i in range(nc - 1)]
    sigma = max(median(diffs) / 0.6745 / math.sqrt(2.0), 0.02)

    def zscore(cost):
        drop = total_sse - cost
        return math.sqrt(max(drop, 0.0)) / sigma if drop > 0 else 0.0

    def pre_lvl(k):
        # robust baseline level before k (60th pct resists low outliers)
        return percentile(yc[:k], 0.60)

    # Valid split k: pre >=6 readings spanning >=10d, post >=7 spanning
    # >=14d. tc is increasing, so the bounds come from two bisects.
    import bisect
    k_lo = max(6, bisect.bisect_left(tc, tc[0] + 10.0) + 1)
    k_hi = min(nc - 7, bisect.bisect_right(tc, tc[-1] - 14.0) - 1)

    # ---- best step (log space) + best rise (raw, continuous) in one pass
    # Rise model: y = L for t < t_k; y = L + s*(t - t_k) after, fitted
    # with the raw prefix sums (Rv: S1=Sv, S2=St, S3=Stt, S4=Stv, S5=Svv).
    LS1, LS2, LS3, LS4, LS5 = Ly
    RS1, RS2, RS3, RS4, RS5 = Rv
    best_step = None  # (cost, k)
    best_rise = None  # (cost, k, slope, L)
    for k in range(k_lo, k_hi + 1):
        s = LS1[k]
        c1 = (LS5[k] - s * s / k) \
            + ((LS5[nc] - LS5[k])
               - (LS1[nc] - s) * (LS1[nc] - s) / (nc - k))
        if best_step is None or c1 < best_step[0]:
            best_step = (c1, k)
        n_post = nc - k
        tk = tc[k]
        L = RS1[k] / k
        sse_pre = RS5[k] - k * L * L
        su = (RS2[nc] - RS2[k]) - n_post * tk
        suu = (RS3[nc] - RS3[k]) - 2.0 * tk * (RS2[nc] - RS2[k]) \
            + n_post * tk * tk
        sw = (RS1[nc] - RS1[k]) - n_post * L
        suw = (RS4[nc] - RS4[k]) - tk * (RS1[nc] - RS1[k]) \
            - L * (RS2[nc] - RS2[k]) + n_post * L * tk
        sww = (RS5[nc] - RS5[k]) - 2.0 * L * (RS1[nc] - RS1[k]) \
            + n_post * L * L
        if suu > 1e-12:
            slope = suw / suu
            sse_post = sww - suw * suw / suu
        else:
            slope = 0.0
            sse_post = sww
        cost = sse_pre + sse_post
        if best_rise is None or cost < best_rise[0]:
            best_rise = (cost, k, slope, L)

    # ---- spike check: a bump that later returns to baseline -------------
    # O(n): a 5-reading window median exceeds the threshold iff at least
    # 3 of its 5 readings do, so window elevation comes from prefix sums
    # of an indicator array (no sort per window). A bump needs >=5
    # elevated readings spanning >=2 days, lasting at most 21 days, and
    # the tail of the series back near baseline.
    spike_onset = None
    base = percentile(yc, 0.40)
    thr5 = base + 0.30
    late = median(yc[nc - 7:])
    HP = [0] * (nc + 1)
    for i in range(nc):
        HP[i + 1] = HP[i] + (1 if yc[i] > thr5 else 0)
    nwin = nc - 4
    j = 0
    while j < nwin:
        if HP[j + 5] - HP[j] >= 3:
            j0 = j
            while j < nwin and HP[j + 5] - HP[j] >= 3:
                j += 1
            j1 = j - 1  # last elevated window index
            bump_idx = list(range(j0, min(nc, j1 + 5)))
            # span/counts use only the readings actually above the
            # threshold: windows straddling a long gap stay elevated
            # even though the bump itself is short.
            elev_idx = [i for i in bump_idx if yc[i] > thr5]
            bump_vals = [yc[i] for i in elev_idx]
            n_elev = len(elev_idx)
            bump_span = tc[elev_idx[-1]] - tc[elev_idx[0]] \
                if n_elev else 0.0
            peak = max(median(yc[q:q + 5]) for q in range(j0, j1 + 1))
            pre_ok = j0 >= 6 and (tc[j0 - 1] - tc[0]) >= 10.0
            post_ok = (nc - j0) >= 7 and (tc[-1] - tc[j0]) >= 14.0
            if n_elev >= 5 and bump_span >= 2.0 and bump_span <= 21.0 \
                    and median(bump_vals) > base + 0.35 \
                    and peak - base > 0.40 \
                    and (late - base) < min(0.35, 0.5 * (peak - base)) \
                    and pre_ok and post_ok:
                spike_onset = tc[elev_idx[0]]
                break
        else:
            j += 1
    if spike_onset is not None:
        return "spike_recovery", spike_onset

    # ---- sustained rise ----------------------------------------------------
    # A rise must fit clearly better than the best step; a step is also
    # fit decently by a rising line, so compare the log-space costs.
    step_sig = False
    if best_step is not None:
        c1, k1 = best_step
        jump = l_mean(k1, nc) - l_mean(0, k1)
        step_sig = jump > 0.12 and zscore(c1) > 6.0
    if best_rise is not None:
        _, k2, slope, L = best_rise
        if L > 0 and slope > 0:
            end_raw = L + slope * (tc[-1] - tc[k2])
            end_elev = LN(end_raw / L) if end_raw > 0 else 0.0
            rise_cost = l_const(0, k2) + l_line(k2, nc)
            step_cost = best_step[0] if best_step is not None else None
            better = step_cost is None or rise_cost < 0.9 * step_cost
            # Guard: the first half of the post segment must already be
            # above the pre level; a departure confined to the tail
            # (rule C territory) is not a rise.
            half = k2 + (nc - k2) // 2
            first_half = median(yc[k2:half]) if half > k2 else 0.0
            if end_elev > 0.30 and zscore(rise_cost) > 6.0 \
                    and (better or not step_sig) \
                    and (first_half - pre_lvl(k2)) > 0.12:
                # Refine the onset: the SSE-optimal split sits late for an
                # accelerating rise. Walk back to the first sustained
                # departure of the 3-point smoothed series above the
                # early pre level + 2.5 sigma.
                onset = tc[k2]
                early = [yc[i] for i in range(k2)
                         if tc[i] < tc[k2] - 15.0]
                lvl = percentile(early, 0.60) if len(early) >= 6 \
                    else pre_lvl(k2)
                thr = lvl + max(2.5 * sigma, 0.15)
                sm = []
                for i in range(nc):
                    if 0 < i < nc - 1:
                        a, b, c = yc[i - 1], yc[i], yc[i + 1]
                        sm.append(a + b + c - min(a, b, c)
                                  - max(a, b, c))
                    elif i == 0:
                        sm.append(0.5 * (yc[0] + yc[1]) if nc > 1
                                  else yc[0])
                    else:
                        sm.append(0.5 * (yc[nc - 2] + yc[nc - 1]))
                for j in range(nc):
                    if tc[j] < tc[k2] - 30.0 or tc[j] > tc[k2]:
                        continue
                    if j + 2 < nc and sm[j] > thr and sm[j + 1] > thr \
                            and sm[j + 2] > thr:
                        onset = tc[j]
                        break
                return "sustained_rise", onset

    # ---- step --------------------------------------------------------------
    if best_step is not None and step_sig:
        c1, k1 = best_step
        late = median(yc[max(k1, nc - 7):])
        # Guard: the first post readings must already be up; a departure
        # confined to the tail (rule C territory) is not a step.
        early_post = median(yc[k1:min(nc, k1 + 5)])
        if (late - pre_lvl(k1)) > 0.10 \
                and (early_post - pre_lvl(k1)) > 0.10:
            return "step_stable", tc[k1]

    # ---- rule C: clear departure only in the last few readings ------------
    # Identify the final elevated run (readings above the early baseline).
    # A restart transient (decaying tail), a return to an earlier high
    # regime, or a lone glitch does not trigger C.
    base_c = median(yc[:max(6, nc // 3)])
    m = nc - 1
    while m >= 0 and yc[m] > base_c + 0.25:
        m -= 1
    run_len = nc - 1 - m
    if 2 <= run_len <= 5 and m >= 0:
        run = yc[m + 1:]
        run_med = median(run)
        if run_med > base_c + 0.35 and yc[-1] > yc[m + 1] - 0.30:
            t_first = tc[m + 1]
            t_prev = max(x for x in ta if x < t_first)
            mid = 0.5 * (t_prev + t_first)
            if ta[-1] - mid < 7.0:
                # return to an earlier high regime?
                returned = False
                for i in range(0, max(0, m - 6)):
                    w = median(yc[i:i + 7])
                    if abs(w - run_med) < 0.20:
                        returned = True
                        break
                if not returned:
                    return "insufficient_data", None

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    for fname in files:
        stem = fname[:-3]
        with open(os.path.join(in_dir, fname), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
