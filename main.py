"""Exact 0/1 knapsack solver, Python 3.13 stdlib only.

Reads a batch from <input>/<id>.in and writes answers to
<output>/<id>.out, where <input>/<output> are MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR when the harness sets them (on the process driver
those are host directories, not the literal /input and /output), and
/input and /output otherwise.  File mode takes priority when the input
directory exists and holds a file.  Falls back to stdin/stdout only
for local manual tests.

Per case, picks the cheapest exact method:
  * all usable items fit -> sum of values
  * DP over capacities when n*W is small
  * DP over values (min weight for a value) when n*total_value is small
  * meet-in-the-middle when n <= 30
  * exact Pareto-frontier pruning otherwise
"""

import os
import sys
from bisect import bisect_right


def _dp_cap(items, W):
    # dp[cap] is the best value with weight <= cap, so every cap up to W
    # must be updated each item: a cap above the running total weight
    # still carries the best value found so far.  (A cumulative-weight
    # cutoff would leave those entries at 0 and lose answers.)
    dp = [0] * (W + 1)
    for w, v in items:
        for cap in range(W, w - 1, -1):
            nv = dp[cap - w] + v
            if nv > dp[cap]:
                dp[cap] = nv
    return dp[W]


def _dp_val(items, W, total_v):
    inf = W + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    cum = 0
    for w, v in items:
        cum += v
        hi = cum if cum < total_v else total_v
        for val in range(hi, v - 1, -1):
            nv = dp[val - v] + w
            if nv < dp[val]:
                dp[val] = nv
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def _subsets(items, W):
    sums = [(0, 0)]
    for w, v in items:
        sums += [(sw + w, sv + v) for sw, sv in sums if sw + w <= W]
    return sums


def _prune(sums):
    sums.sort()
    pw = []
    pv = []
    best = -1
    for w, v in sums:
        if pw and pw[-1] == w:
            # same weight: keep only the largest value (sorted ascending)
            pv[-1] = v
            best = v
            continue
        if v > best:
            pw.append(w)
            pv.append(v)
            best = v
    return pw, pv


def _mitm(items, W):
    n = len(items)
    h = n // 2
    lw, lv = _prune(_subsets(items[:h], W))
    rw, rv = _prune(_subsets(items[h:], W))
    ans = 0
    if len(lw) <= len(rw):
        for w, v in zip(lw, lv):
            i = bisect_right(rw, W - w) - 1
            if i >= 0:
                s = v + rv[i]
                if s > ans:
                    ans = s
    else:
        for w, v in zip(rw, rv):
            i = bisect_right(lw, W - w) - 1
            if i >= 0:
                s = v + lv[i]
                if s > ans:
                    ans = s
    return ans


def _pareto(items, W):
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        if not cand:
            continue
        merged = frontier + cand
        merged.sort()
        new = []
        best = -1
        for fw, fv in merged:
            if new and new[-1][0] == fw:
                new[-1] = (fw, fv)
                best = fv
                continue
            if fv > best:
                new.append((fw, fv))
                best = fv
        frontier = new
    return frontier[-1][1] if frontier else 0


def solve_one(items, W):
    # Filter to usable, positive-value items; free (weight 0) items are
    # always taken.  Zero-value items never help.
    usable = []
    free = 0
    total_w = 0
    total_v = 0
    for w, v in items:
        if v <= 0:
            continue
        if w <= 0:
            free += v
            continue
        if w > W:
            continue
        usable.append((w, v))
        total_w += w
        total_v += v
    if not usable:
        return free
    if total_w <= W:
        return free + total_v

    n = len(usable)
    cap_cost = n * (W + 1)
    val_cost = n * (total_v + 1)
    if n <= 34:
        mitm_cost = (1 << (n // 2)) + (1 << (n - n // 2))
    else:
        mitm_cost = 1 << 62

    # Cheapest exact method, with a per-subset weight for meet-in-the-middle
    # (its Python-level work per subset is heavier than a DP cell).
    mitm_eff = mitm_cost * 4
    if cap_cost <= 2000000 or val_cost <= 2000000 or n <= 30:
        if mitm_eff <= cap_cost and mitm_eff <= val_cost:
            return free + _mitm(usable, W)
        if cap_cost <= val_cost:
            return free + _dp_cap(usable, W)
        return free + _dp_val(usable, W, total_v)
    return free + _pareto(usable, W)


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    data = None
    out_path = None
    try:
        names = os.listdir(input_dir)
    except OSError:
        names = []
    if names:
        files = sorted(
            nm for nm in names if os.path.isfile(os.path.join(input_dir, nm))
        )
        if files:
            in_name = files[0]
            stem = in_name.rsplit(".", 1)[0] if "." in in_name else in_name
            out_path = os.path.join(output_dir, stem + ".out")
            with open(os.path.join(input_dir, in_name), "rb") as f:
                data = f.read()
    if data is None:
        data = sys.stdin.buffer.read()
    if not data:
        if out_path is not None:
            os.makedirs(output_dir, exist_ok=True)
            with open(out_path, "w") as f:
                f.write("")
        return

    a = list(map(int, data.split()))
    if not a:
        return
    t = a[0]
    p = 1
    out = []
    append = out.append
    for _ in range(t):
        if p + 1 >= len(a):
            break
        n = a[p]
        W = a[p + 1]
        p += 2
        if n:
            items = [(a[i], a[i + 1]) for i in range(p, p + 2 * n, 2)]
            p += 2 * n
            append(str(solve_one(items, W)))
        else:
            append("0")
    text = "\n".join(out)
    if out:
        text += "\n"
    if out_path is not None:
        os.makedirs(output_dir, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
