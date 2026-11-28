"""gamerec_stats — statistics over the batch tables (L3).

    python -m mining.gamerec stats RUN [RUN ...] [--section NAME]

Sections:

  outcome    how the games ended (the log's LOSS covers four endings)
  features   wins vs losses per game feature: Cliff's delta with a
             bootstrap interval, a permutation p-value stratified by run
             (so Hard vs Harder does not masquerade as a cause), and
             Benjamini-Hochberg q-values for the many comparisons
  fights     fight-level model: value traded ~ pre-fight strength ratio,
             then which micro measures explain the residual (where
             execution, not numbers, decided the fight)
  loss       loss attribution: the costliest fight, when the army fell
             behind for good, what the bot believed when it attacked
  calib      calibration of the fight predictor (per log battle and per
             fight) against replay deaths
  attacks    every launched attack: believed vs true strength ratio
  events     event study: army deaths just before and after each logged
             decision (launch, recall, cliff-guard charge / pullout, ...)

Every table prints its sample sizes. "ns" marks anything whose interval
includes zero or whose q-value is above 0.10.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy import stats as ss

from . import gamerec_data as D

RNG_SEED = 20261127
N_BOOT = 2000
N_PERM = 4000


# ── small tools ─────────────────────────────────────────────────────────

def cliffs_delta(a, b) -> float:
    """P(a > b) - P(a < b). +1 = every a above every b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    r = ss.rankdata(np.concatenate([a, b]))
    u = r[:len(a)].sum() - len(a) * (len(a) + 1) / 2
    return 2 * u / (len(a) * len(b)) - 1


def strat_delta(x, y, strata) -> float:
    """Cliff's delta computed inside each stratum (run) and averaged
    with weights n1*n0, so a difference between runs cannot create it."""
    x, y, strata = np.asarray(x, float), np.asarray(y, int), np.asarray(strata)
    num = den = 0.0
    for s in np.unique(strata):
        m = strata == s
        a, b = x[m & (y == 1)], x[m & (y == 0)]
        if len(a) and len(b):
            w = len(a) * len(b)
            num += w * cliffs_delta(a, b)
            den += w
    return num / den if den else float("nan")


def strat_perm_p(x, y, strata, n_perm=N_PERM, rng=None) -> float:
    """Two-sided permutation p for 'x differs between y=1 and y=0',
    permuting y within each stratum (run). Statistic: summed centred
    rank-sum of the y=1 group, ranks taken within stratum."""
    rng = rng or np.random.default_rng(RNG_SEED)
    x, y, strata = np.asarray(x, float), np.asarray(y, int), np.asarray(strata)
    parts = []
    for s in np.unique(strata):
        m = strata == s
        if y[m].sum() == 0 or y[m].sum() == m.sum():
            continue                      # no contrast inside this stratum
        r = ss.rankdata(x[m])
        parts.append((r - r.mean(), y[m].copy()))
    if not parts:
        return float("nan")
    obs = sum(float((r * yy).sum()) for r, yy in parts)
    hits = 0
    for _ in range(n_perm):
        t = 0.0
        for r, yy in parts:
            t += float((r * rng.permutation(yy)).sum())
        hits += abs(t) >= abs(obs) - 1e-12
    return (hits + 1) / (n_perm + 1)


def bh(pvals):
    """Benjamini-Hochberg q-values (nan stays nan)."""
    p = np.asarray(pvals, float)
    q = np.full(len(p), np.nan)
    idx = np.where(~np.isnan(p))[0]
    if len(idx) == 0:
        return q
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank, i in zip(range(m, 0, -1), order[::-1]):
        prev = min(prev, p[i] * m / rank)
        q[i] = prev
    return q


def boot_ci(stat, groups, n_boot=N_BOOT, rng=None):
    """Percentile 95% interval of stat(list_of_rows) resampling whole
    groups (games, or games within a run) with replacement."""
    rng = rng or np.random.default_rng(RNG_SEED)
    keys = list(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        rows = [r for i in pick for r in groups[keys[i]]]
        try:
            v = stat(rows)
        except Exception:
            continue
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if len(vals) < 50:
        return (float("nan"), float("nan"))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def _fmt(x, nd=2, w=7):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return " " * (w - 1) + "-"
    return f"{x:{w}.{nd}f}"


def _p(p) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "-"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def _sig(lo, hi, q=None):
    if lo is None or math.isnan(lo):
        return "ns"
    if lo <= 0 <= hi:
        return "ns"
    if q is not None and not math.isnan(q) and q > 0.10:
        return "ns"
    return "**"


# ── outcome ─────────────────────────────────────────────────────────────

def sec_outcome(games, fights=()):
    print("\n── OUTCOME: how the games ended " + "─" * 40)
    print("The log's outcome row says only WIN or LOSS. From the replay and "
          "the last snapshot:\n"
          "  victory     enemy eliminated\n"
          "  eliminated  our last structure died\n"
          "  time_limit  the bot left at the 20:00 game-time cap\n"
          "  left_game   the bot left with its base standing (its resign rule: "
          "largest enemy army ever\n"
          "              seen minus our army now > 2000; the log does not "
          "record this)")
    for run in sorted({g["run"] for g in games}):
        gs = [g for g in games if g["run"] == run]
        w = sum(g["win"] for g in gs)
        lo, hi = wilson(w, len(gs))
        print(f"\n{run}: {w} wins / {len(gs) - w} losses "
              f"({100 * w / len(gs):.0f}%, 95% interval {100 * lo:.0f}-{100 * hi:.0f}%)")
        c = Counter((g["end_reason"], g["cause"]) for g in gs)
        for (reason, cause), n in sorted(c.items(), key=lambda kv: -kv[1]):
            sub = [g for g in gs if g["end_reason"] == reason and g["cause"] == cause]
            T = np.median([g["duration"] for g in sub])
            race = Counter(g["race"] for g in sub)
            print(f"  {n:3d}  {reason:11s} {cause:26s} median length "
                  f"{D.mmss(T)}  races {dict(race)}")
        for key in ("race", "map"):
            c = Counter((g[key], g["win"]) for g in gs)
            print(f"  by {key}: " + ", ".join(
                f"{k} {c[(k, 1)]}W/{c[(k, 0)]}L"
                for k in sorted({g[key] for g in gs})))
    left = [g for g in games if g["end_reason"] == "left_game"]
    if left:
        r = np.array([(g["end_army_us"] + 100) / (g["end_army_them"] + 100)
                      for g in left])
        inc = sum(1 for g in left if g["end_income_us"] > g["end_income_them"])
        wk = sum(1 for g in left if g["end_workers_us"] > g["end_workers_them"])
        print(f"\nleft_game losses (n={len(left)}): real army value ratio us/them "
              f"when the bot left: median {np.median(r):.2f}, "
              f"{sum(r >= 0.8)} at >= 0.8, {sum(r >= 1.0)} at >= 1.0; our income "
              f"was higher in {inc}, our worker count higher in {wk}; our "
              f"structures standing: median "
              f"{np.median([g['end_structs_left'] for g in left]):.0f}")
        lab, gaps = Counter(), []
        for g in left:
            fs = [f for f in fights if f["run"] == g["run"] and f["gid"] == g["gid"]
                  and f["label"] != "minor"]
            if fs:
                last = max(fs, key=lambda f: f["t0"] + f["dur"])
                lab[last["label"]] += 1
                gaps.append(g["duration"] - (last["t0"] + last["dur"]))
        if gaps:
            print(f"  the bot left a median {np.median(gaps):.1f} s after the last "
                  f"death of a major fight (max {max(gaps):.1f} s); that last "
                  f"fight, by value traded: won {lab['won']}, even {lab['even']}, "
                  f"lost {lab['lost']}")
    tl = [g for g in games if g["end_reason"] == "time_limit"]
    if tl:
        print(f"time_limit losses (n={len(tl)}): army value at 20:00 us "
              + ", ".join(f"{g['end_army_us']} vs {g['end_army_them']}" for g in tl)
              + "; enemy workers left " + ", ".join(
                  str(g["end_workers_them"]) for g in tl))


# ── features: wins vs losses ────────────────────────────────────────────

SKIP_FEATURES = {"win", "duration", "wall_s_est", "worst_net", "worst_t",
                 "t_army_behind", "n_won", "n_lost", "n_even", "n_wipes"}
# worst_net, n_won ... are summaries of the result itself, not causes.


def _feature_table(rows, y, strata, feats, min_n=5):
    out = []
    rng = np.random.default_rng(RNG_SEED)
    y = np.asarray(y, int)
    strata = np.asarray(strata)
    for f in feats:
        v = np.array([np.nan if r.get(f) is None or isinstance(r.get(f), str)
                      else float(r[f]) for r in rows])
        ok = ~np.isnan(v)
        a, b = v[ok & (y == 1)], v[ok & (y == 0)]
        if len(a) < min_n or len(b) < min_n:
            continue
        if np.nanstd(v[ok]) == 0:
            continue
        d = strat_delta(v[ok], y[ok], strata[ok])
        groups = defaultdict(list)
        for i in np.where(ok)[0]:
            groups[i].append((v[i], y[i], strata[i]))

        def stat(rs):
            return strat_delta([r[0] for r in rs], [r[1] for r in rs],
                               [r[2] for r in rs])
        lo, hi = boot_ci(stat, groups, n_boot=600, rng=rng)
        p = strat_perm_p(v[ok], y[ok], strata[ok], n_perm=2000, rng=rng)
        binary = set(np.unique(v[ok])) <= {0.0, 1.0}
        out.append(dict(f=f, na=len(a), nb=len(b),
                        ma=(a.mean() if binary else np.median(a)),
                        mb=(b.mean() if binary else np.median(b)),
                        binary=binary, d=d, lo=lo, hi=hi, p=p))
    q = bh([r["p"] for r in out])
    for r, qq in zip(out, q):
        r["q"] = qq
    out.sort(key=lambda r: (r["p"] if r["p"] == r["p"] else 9, -abs(r["d"])))
    return out


def _print_features(tab, la, lb, top=24):
    print(f"  {'feature':26s} {'n':>7s} {la:>9s} {lb:>9s}  {'delta':>6s} "
          f"{'95% interval':>15s} {'p':>6s} {'q':>6s}")
    for r in tab[:top]:
        unit = "%" if r["binary"] else ""
        ma = 100 * r["ma"] if r["binary"] else r["ma"]
        mb = 100 * r["mb"] if r["binary"] else r["mb"]
        nd = 2 if (not r["binary"] and max(abs(ma), abs(mb)) < 10) else \
            (1 if max(abs(ma), abs(mb)) < 100 or r["binary"] else 0)
        print(f"  {r['f']:26s} {r['na']:3d}/{r['nb']:<3d} {ma:8.{nd}f}{unit or ' '} "
              f"{mb:8.{nd}f}{unit or ' '} {r['d']:+6.2f} "
              f"[{r['lo']:+5.2f},{r['hi']:+5.2f}] {r['p']:6.3f} {r['q']:6.3f} "
              f"{_sig(r['lo'], r['hi'], r['q'])}")
    left = len(tab) - top
    if left > 0:
        print(f"  ... {left} more features, none with a smaller p "
              f"(smallest q among them {min(r['q'] for r in tab[top:]):.2f})")


def sec_features(games, top=24):
    print("\n── FEATURES: what differs between wins and losses " + "─" * 22)
    print("delta = Cliff's delta, P(win game higher) - P(loss game higher), "
          "computed inside each run and\naveraged; pooled medians shown (rates "
          "for yes/no features). p = permutation test with outcomes\nshuffled "
          "inside each run; q = false-discovery rate over all features tested.")
    feats = [k for k in games[0] if k not in SKIP_FEATURES
             and not k.startswith("end_") and not k.startswith("worst")
             and k not in ("run", "gid", "map", "race", "difficulty",
                           "end_reason", "cause")]
    y = [g["win"] for g in games]
    strata = [g["run"] for g in games]
    nw, nl = sum(y), len(y) - sum(y)
    print(f"\n[1] wins (n={nw}) vs all losses (n={nl}), stratified by run")
    tab = _feature_table(games, y, strata, feats)
    _print_features(tab, "wins", "losses", top)

    early = [g for g in games if g["cause"] == "killed_early"]
    if len(early) >= 5:
        runs = {g["run"] for g in early}
        pool = [g for g in games if g["run"] in runs]
        f4 = [k for k in feats if k.endswith("_240") or k in (
            "t_barracks", "t_base2_us", "t_base2_them", "t_factory",
            "t_engineeringbay")]
        y2 = [int(g["cause"] != "killed_early") for g in pool]
        print(f"\n[2] survived (n={sum(y2)}) vs killed before 8:00 "
              f"(n={len(y2) - sum(y2)}), features known by 4:00, runs: "
              f"{', '.join(sorted(runs))}")
        tab = _feature_table(pool, y2, [g["run"] for g in pool], f4)
        _print_features(tab, "survived", "killed", 14)
        c = Counter((g["race"], g["cause"] == "killed_early") for g in pool)
        print("  killed early by enemy race: " + ", ".join(
            f"{r} {c[(r, True)]}/{c[(r, True)] + c[(r, False)]}"
            for r in sorted({g["race"] for g in pool})))
        tt = [[c[("T", True)], c[("T", False)]],
              [sum(c[(r, True)] for r in "PZ"), sum(c[(r, False)] for r in "PZ")]]
        print(f"  Terran vs other races, Fisher exact p = "
              f"{ss.fisher_exact(tt)[1]:.4f}")


# ── fights: the model ───────────────────────────────────────────────────

MICRO = ["fire_share", "fire_in_share", "fire_out_share", "hold_share",
         "approach_share", "retreat_share", "idle_share", "inrange_us",
         "inrange_them", "range_edge", "engaged_peak", "t_first_shot",
         "shot_lag", "arrival_spread_s", "arrive10_share", "never_fired_share",
         "late_join_share", "focus_hhi", "targets_per_tick", "commit_share",
         "nofire_taken_share", "uphill_share", "unseen_dmg_share", "spread_us",
         "dps_eff", "dps_eff_inrange", "dmg_conv"]
OUTCOME_LIKE = {"dps_eff", "dps_eff_inrange", "dmg_conv"}
JOINT = ["fire_in_share", "hold_share", "approach_share", "range_edge",
         "arrive10_share", "focus_hhi", "shot_lag", "commit_share",
         "uphill_share"]


def _fight_sample(fights):
    out = []
    for f in fights:
        if f["label"] == "minor" or not f["logged"]:
            continue
        if not f["ratio"] or (f["n_us"] or 0) < 5 or (f["n_them"] or 0) < 3:
            continue
        if (f["us_ws"] or 0) < 30:
            continue
        f = dict(f)
        f["x"] = float(np.clip(math.log(f["ratio"]), -math.log(8), math.log(8)))
        f["range_edge"] = (None if f["inrange_us"] is None
                           or f["inrange_them"] is None
                           else f["inrange_us"] - f["inrange_them"])
        f["defence"] = int(f["kind"] == "defence")
        out.append(f)
    return out


def _ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    sst = ((y - y.mean()) ** 2).sum()
    return beta, res, 1 - (res ** 2).sum() / sst if sst > 0 else float("nan")


def _design(rows, cols, means=None, sds=None):
    M = np.array([[np.nan if r.get(c) is None else float(r[c]) for c in cols]
                  for r in rows])
    if means is None:
        means = np.nanmedian(M, axis=0)
        sds = np.nanstd(M, axis=0)
        sds[sds == 0] = 1.0
    M = np.where(np.isnan(M), means, M)
    return (M - means) / sds, means, sds


def _cv_r2(rows, cols_std, key):
    """Leave-one-game-out R^2 of y ~ 1 + x + standardised cols."""
    y = np.array([r["score_army"] for r in rows])
    groups = np.array([key(r) for r in rows])
    pred = np.zeros(len(rows))
    for gk in np.unique(groups):
        te = groups == gk
        tr = ~te
        trr = [r for r, m in zip(rows, tr) if m]
        ter = [r for r, m in zip(rows, te) if m]
        Z, mu, sd = _design(trr, cols_std)
        Zt, _, _ = _design(ter, cols_std, mu, sd)
        X = np.column_stack([np.ones(tr.sum()), [r["x"] for r in trr], Z])
        Xt = np.column_stack([np.ones(te.sum()), [r["x"] for r in ter], Zt])
        beta, *_ = np.linalg.lstsq(X, y[tr], rcond=None)
        pred[te] = Xt @ beta
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def sec_fights(fights, top=10):
    print("\n── FIGHTS: numbers vs execution " + "─" * 40)
    key = lambda r: f"{r['run']}/{r['gid']}"
    major = [f for f in fights if f["label"] != "minor"]
    print("all fights that destroyed >= 300 resources:")
    print(f"  {'run':24s} {'kind':9s} {'n':>4s} {'won':>4s} {'even':>5s} "
          f"{'lost':>5s} {'wiped':>6s} {'army lost':>10s} {'army killed':>12s} "
          f"{'median ratio':>13s}")
    for run in sorted({f["run"] for f in major}):
        for kind in ("attack", "defence", "skirmish"):
            fs = [f for f in major if f["run"] == run and f["kind"] == kind]
            if not fs:
                continue
            c = Counter(f["label"] for f in fs)
            rt = [f["ratio"] for f in fs if f["ratio"]]
            print(f"  {run:24s} {kind:9s} {len(fs):4d} {c['won']:4d} "
                  f"{c['even']:5d} {c['lost']:5d} {sum(f['wiped'] for f in fs):6d} "
                  f"{sum(f['us_lost_army'] for f in fs):10d} "
                  f"{sum(f['them_lost_army'] for f in fs):12d} "
                  f"{(np.median(rt) if rt else float('nan')):13.2f}")

    S = _fight_sample(fights)
    n_games = len({key(f) for f in S})
    print(f"\nmodel sample: {len(S)} fights from {n_games} games (logged, "
          f">= 5 of ours vs >= 3 of theirs, >= 30 tracked weapon unit-seconds)")
    if len(S) < 20:
        print("  too few fights for a model")
        return
    y = np.array([f["score_army"] for f in S])
    x = np.array([f["x"] for f in S])
    X0 = np.column_stack([np.ones(len(S)), x])
    b0, res0, r2_0 = _ols(X0, y)
    groups = defaultdict(list)
    for f, e in zip(S, res0):
        f["resid"] = float(e)
        groups[key(f)].append(f)

    def slope(rows):
        yy = np.array([r["score_army"] for r in rows])
        xx = np.array([r["x"] for r in rows])
        return _ols(np.column_stack([np.ones(len(rows)), xx]), yy)[0][1]
    lo, hi = boot_ci(slope, groups)
    print("  outcome  y = ln((army value we killed + 100) / (army value we "
          "lost + 100)); y > 0: we won the trade")
    print("  numbers  x = ln(strength ratio) from micro_eval.evaluate on "
          "everything each side committed")
    print(f"  base model y = {b0[0]:+.2f} {b0[1]:+.2f}·x   slope 95% interval "
          f"[{lo:.2f}, {hi:.2f}] (bootstrap over games), R² = {r2_0:.2f}, "
          f"leave-one-game-out R² = {_cv_r2(S, [], key):.2f}")
    print(f"  at an even strength ratio the model expects y = {b0[0]:+.2f} "
          f"(value ratio {math.exp(b0[0]):.2f}); residual sd {res0.std():.2f}")
    X1 = np.column_stack([X0, [f["defence"] for f in S],
                          [f["run"] == S[0]["run"] for f in S]])
    b1, _, r2_1 = _ols(X1, y)
    print(f"  adding 'defence at home' and the run: R² = {r2_1:.2f} "
          f"(defence {b1[2]:+.2f})")

    # the same residual with the fight's setting removed as well: a long
    # siege we are winning has stragglers and idle units for reasons that
    # have nothing to do with how the shooting went
    Xc = np.column_stack([X0, [f["defence"] for f in S],
                          [math.log(max(f["dur"], 5.0)) for f in S],
                          [math.log(max(f["n_us"], 1)) for f in S]])
    _, resc, r2_c = _ols(Xc, y)
    for f, e in zip(S, resc):
        f["resid_ctx"] = float(e)
    print("\n  which micro measures go with the residual (execution beyond "
          "numbers)? Spearman rho of the\n  base-model residual with each "
          "measure; interval = bootstrap over games; q = false-discovery rate;"
          f"\n  rho_ctx = same after also removing fight setting (defence, "
          f"ln duration, ln size; R² {r2_c:.2f})")
    rng = np.random.default_rng(RNG_SEED)
    tab = []
    for mname in MICRO:
        rows = [f for f in S if f.get(mname) is not None]
        if len(rows) < 20:
            continue
        v = np.array([f[mname] for f in rows], float)
        e = np.array([f["resid"] for f in rows])
        if np.std(v) == 0:
            continue
        rho, p = ss.spearmanr(v, e)
        g2 = defaultdict(list)
        for f in rows:
            g2[key(f)].append(f)

        def st(rs, mname=mname):
            return ss.spearmanr([r[mname] for r in rs],
                                [r["resid"] for r in rs])[0]
        lo, hi = boot_ci(st, g2, n_boot=800, rng=rng)
        won = np.median([f[mname] for f in rows if f["label"] == "won"] or [np.nan])
        lost = np.median([f[mname] for f in rows if f["label"] == "lost"] or [np.nan])
        rho_c, p_c = ss.spearmanr(v, [f["resid_ctx"] for f in rows])
        tab.append(dict(m=mname, n=len(rows), rho=rho, p=p, lo=lo, hi=hi,
                        won=won, lost=lost, rho_c=rho_c, p_c=p_c))
    q = bh([t["p"] for t in tab])
    for t, qq in zip(tab, q):
        t["q"] = qq
    tab.sort(key=lambda t: -abs(t["rho"]))
    qc = bh([t["p_c"] for t in tab])
    print(f"  {'measure':20s} {'n':>4s} {'rho':>6s} {'95% interval':>15s} "
          f"{'q':>6s}    {'rho_ctx':>7s} {'q_ctx':>6s}  {'median in won':>13s} "
          f"{'in lost':>8s}")
    for t, qq in zip(tab, qc):
        star = "†" if t["m"] in OUTCOME_LIKE else " "
        print(f"  {t['m']:19s}{star} {t['n']:4d} {t['rho']:+6.2f} "
              f"[{t['lo']:+5.2f},{t['hi']:+5.2f}] {t['q']:6.3f} "
              f"{_sig(t['lo'], t['hi'], t['q'])}  {t['rho_c']:+7.2f} {qq:6.3f}  "
              f"{t['won']:13.2f} {t['lost']:8.2f}")
    print("  † partly the outcome itself (damage that landed), not a cause")

    print("\n  fights by the decision taken inside them (attack fights in "
          "the model sample):")
    A = [f for f in S if f["kind"] == "attack"]
    base = [f for f in A if not (f.get("cliff_charge") or f.get("cliff_pullout")
                                 or f.get("recalled"))]
    print(f"  {'decision':22s} {'n':>4s} {'lost':>5s} {'wiped':>6s} "
          f"{'median resid':>13s} {'median hold':>12s} {'p vs none':>10s}")
    for nme, rs in (("none", base),
                    ("cliff_guard charge", [f for f in A if f.get("cliff_charge")]),
                    ("cliff_guard pullout", [f for f in A if f.get("cliff_pullout")
                                             and not f.get("cliff_charge")]),
                    ("attack_recall", [f for f in A if f.get("recalled")])):
        if not rs:
            continue
        pv = (ss.mannwhitneyu([f["resid"] for f in rs],
                              [f["resid"] for f in base]).pvalue
              if rs is not base and len(rs) >= 3 and len(base) >= 3
              else float("nan"))
        print(f"  {nme:22s} {len(rs):4d} "
              f"{100 * np.mean([f['label'] == 'lost' for f in rs]):4.0f}% "
              f"{100 * np.mean([f['wiped'] for f in rs]):5.0f}% "
              f"{np.median([f['resid'] for f in rs]):+13.2f} "
              f"{np.median([f['hold_share'] or 0 for f in rs]):12.2f} "
              f"{_p(pv):>10s}")

    chg = [f["resid"] for f in A if f.get("cliff_charge")]
    pul = [f["resid"] for f in A if f.get("cliff_pullout")
           and not f.get("cliff_charge")]
    if len(chg) >= 5 and len(pul) >= 5:
        print(f"  charge vs pullout (same trigger, different response): "
              f"Mann-Whitney p = {ss.mannwhitneyu(chg, pul).pvalue:.3f}")

    cols = JOINT
    Z, mu, sd = _design(S, cols)
    X2 = np.column_stack([X0, Z])
    b2, res2, r2_2 = _ols(X2, y)

    def joint(rows):
        yy = np.array([r["score_army"] for r in rows])
        ZZ, _, _ = _design(rows, cols, mu, sd)
        XX = np.column_stack([np.ones(len(rows)), [r["x"] for r in rows], ZZ])
        return np.linalg.lstsq(XX, yy, rcond=None)[0]
    rng = np.random.default_rng(RNG_SEED)
    keys = list(groups)
    boots = []
    for _ in range(1000):
        pick = rng.integers(0, len(keys), len(keys))
        rows = [r for i in pick for r in groups[keys[i]]]
        boots.append(joint(rows))
    boots = np.array(boots)
    cv0, cv2 = _cv_r2(S, [], key), _cv_r2(S, cols, key)
    print(f"\n  joint model y ~ x + {len(cols)} micro measures (each in "
          f"standard deviations): R² {r2_0:.2f} -> {r2_2:.2f}; "
          f"leave-one-game-out R² {cv0:.2f} -> {cv2:.2f}")
    print(f"  {'term':20s} {'coef':>6s} {'95% interval':>15s}")
    names = ["ln strength ratio"] + cols
    for i, nme in enumerate(names):
        lo, hi = np.percentile(boots[:, i + 1], [2.5, 97.5])
        print(f"  {nme:20s} {b2[i + 1]:+6.2f} [{lo:+5.2f},{hi:+5.2f}] "
              f"{_sig(lo, hi)}")
    print("  caution: measures are taken during the fight, so some are "
          "consequences as much as causes\n  (a force that is dying fires "
          "less); treat a coefficient as a lead to check in `gamerec fight`.")

    S.sort(key=lambda f: f["resid"])
    print(f"\n  fights lost by more than the numbers predicted (most negative "
          f"residual; lost / killed = army value):")
    hdr = (f"  {'run/game/fight':32s} {'kind':8s} {'us':>3s} {'them':>4s} "
           f"{'ratio':>5s} {'lost':>6s} {'killed':>6s} {'resid':>6s}  "
           f"fire_in hold  walk  edge  arr10 uphill")

    def line(f):
        e = f["range_edge"]
        return (f"  {f['run'][-14:] + ' ' + f['gid'] + ' ' + f['fid']:32s} "
                f"{f['kind']:8s} {f['n_us']:3d} {f['n_them']:4d} {f['ratio']:5.2f} "
                f"{f['us_lost_army']:6d} {f['them_lost_army']:6d} "
                f"{f['resid']:+6.2f}  {_fmt(f['fire_in_share'], 2, 6)} "
                f"{_fmt(f['hold_share'], 2, 5)} {_fmt(f['approach_share'], 2, 5)} "
                f"{_fmt(e, 2, 5)} {_fmt(f.get('arrive10_share'), 2, 5)} "
                f"{_fmt(f['uphill_share'], 2, 5)}")
    print(hdr)
    for f in S[:top]:
        print(line(f))
    print("  fights won by more than the numbers predicted:")
    for f in S[::-1][:max(4, top // 2)]:
        print(line(f))


# ── loss attribution ────────────────────────────────────────────────────

def sec_loss(games, fights):
    print("\n── LOSS ATTRIBUTION " + "─" * 52)
    losses = [g for g in games if not g["win"]]
    wins = [g for g in games if g["win"]]
    if not losses:
        print("no losses")
        return
    print(f"{len(losses)} losses. worst fight = the fight with the largest "
          f"net value loss (killed - lost);\nbehind@ = from when our army value "
          f"stayed under 60% of theirs to the end ('-' = never).")
    print(f"  {'run/game':19s} {'vs':2s} {'end':>5s} {'cause':24s} "
          f"{'worst fight':>11s} {'at':>5s} {'where':13s} {'net':>6s} "
          f"{'behind@':>7s} {'belief':>6s} {'true':>5s} {'army us/them':>12s}")
    for g in sorted(losses, key=lambda g: (g["cause"], g["run"], g["gid"])):
        print(f"  {g['run'][-14:] + ' ' + g['gid']:19s} {g['race']:2s} "
              f"{D.mmss(g['duration']):>5s} {g['cause']:24s} "
              f"{g['worst_fid'] or '-':>11s} {D.mmss(g['worst_t']):>5s} "
              f"{(g['worst_where'] or '-'):13s} {_fmt(g['worst_net'], 0, 6)} "
              f"{D.mmss(g['t_army_behind']):>7s} "
              f"{_fmt(g['first_attack_believed'], 2, 6)} "
              f"{_fmt(g['first_attack_true'], 2, 5)} "
              f"{g['end_army_us'] or 0:6d}/{g['end_army_them'] or 0:<6d}")
    print("\n  by cause: value we lost / killed in fights, split by fight kind "
          "(medians per game)")
    print(f"  {'cause':26s} {'n':>3s} {'attack':>15s} {'defence':>15s} "
          f"{'skirmish':>13s} {'worst net':>10s}")
    groups = defaultdict(list)
    for g in losses:
        groups[g["cause"]].append(g)
    groups["(wins)"] = wins
    for cause, gs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if not gs:
            continue
        med = lambda k: np.median([g[k] or 0 for g in gs])
        print(f"  {cause:26s} {len(gs):3d} "
              f"{med('attack_us_lost'):7.0f}/{med('attack_them_lost'):<7.0f} "
              f"{med('defence_us_lost'):7.0f}/{med('defence_them_lost'):<7.0f} "
              f"{med('skirmish_us_lost'):6.0f}/{med('skirmish_them_lost'):<6.0f} "
              f"{med('worst_net'):10.0f}")
    tot = defaultdict(lambda: [0, 0])
    for f in fights:
        k = (f["win"], f["kind"])
        tot[k][0] += f["us_lost_value"]
        tot[k][1] += f["them_lost_value"]
    print("  totals: " + "; ".join(
        f"{'wins' if w else 'losses'} {kind} -{a}/+{b}"
        for (w, kind), (a, b) in sorted(tot.items(), reverse=True)))
    b = [g["t_army_behind"] for g in losses if g["t_army_behind"] is not None]
    print(f"\n  army fell behind for good in {len(b)} of {len(losses)} losses"
          + (f": median at {D.mmss(np.median(b))} (range {D.mmss(min(b))}-"
             f"{D.mmss(max(b))}); the game ended a median "
             f"{np.median([g['duration'] - g['t_army_behind'] for g in losses if g['t_army_behind'] is not None]):.0f} s later"
             if b else ""))
    nb = [g for g in losses if g["t_army_behind"] is None]
    print(f"  never behind by that measure: {len(nb)} losses "
          f"({dict(Counter(g['cause'] for g in nb))})")


# ── calibration ─────────────────────────────────────────────────────────

WINV = ("WIN", "PYRRHIC_WIN")


def sec_calib(frags, fights):
    print("\n── CALIBRATION of the fight predictor " + "─" * 34)
    rows = [f for f in frags if f["pred_win_p"] is not None
            and f["first_verdict_true"] is not None]
    print(f"[1] per log battle (n={len(rows)}): battle_start's win probability "
          f"vs what happened to that roster.\n    'log' = the verdict the bot "
          f"wrote (a unit that left vision counts as killed; for battles with\n"
          f"    several rosters it is the last roster's verdict). 'replay' = "
          f"same rule on the first roster,\n    deaths from the replay.")
    print(f"    {'predicted p':13s} {'n':>5s} {'mean p':>7s} {'log win%':>9s} "
          f"{'replay win%':>12s} {'replay: nobody died':>20s}")
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        rs = [f for f in rows if lo <= f["pred_win_p"] < hi]
        if not rs:
            continue
        lw = [f for f in rs if f["verdict_log"] is not None]
        print(f"    {lo:.1f} - {min(hi, 1.0):.1f}     {len(rs):5d} "
              f"{np.mean([f['pred_win_p'] for f in rs]):7.2f} "
              f"{100 * np.mean([f['verdict_log'] in WINV for f in lw]) if lw else float('nan'):8.0f}% "
              f"{100 * np.mean([f['first_verdict_true'] in WINV for f in rs]):11.0f}% "
              f"{100 * np.mean([f['first_verdict_true'] == 'DISENGAGE' for f in rs]):19.0f}%")
    lw = [f for f in rows if f["verdict_log"] is not None]
    bl = np.mean([(f["pred_win_p"] - (f["verdict_log"] in WINV)) ** 2 for f in lw])
    bt = np.mean([(f["pred_win_p"] - (f["first_verdict_true"] in WINV)) ** 2
                  for f in rows])
    dec = [f for f in rows if f["first_verdict_true"] != "DISENGAGE"]
    bd = np.mean([(f["pred_win_p"] - (f["first_verdict_true"] in WINV)) ** 2
                  for f in dec]) if dec else float("nan")
    print(f"    Brier score (0 = perfect, 0.25 = coin): vs log verdict "
          f"{bl:.3f}; vs replay {bt:.3f}; vs replay on the {len(dec)} battles "
          f"where somebody died {bd:.3f}")

    S = _fight_sample(fights)
    print(f"\n[2] per fight (n={len(S)}, same sample as the fight model): "
          f"strength ratio of everything committed\n    vs who won the army-"
          f"value trade (replay).")
    print(f"    {'strength ratio':15s} {'n':>4s} {'predicted p':>12s} "
          f"{'won trade':>10s} {'95% interval':>14s} {'we were wiped':>14s}")
    edges = [0, 0.5, 0.8, 1.25, 2.0, 1e9]
    names = ["< 0.5", "0.5 - 0.8", "0.8 - 1.25", "1.25 - 2", "> 2"]
    for (lo, hi), nme in zip(zip(edges[:-1], edges[1:]), names):
        rs = [f for f in S if lo <= f["ratio"] < hi]
        if not rs:
            continue
        k = sum(f["score_army"] > 0 for f in rs)
        a, b = wilson(k, len(rs))
        print(f"    {nme:15s} {len(rs):4d} "
              f"{np.mean([f['win_p'] for f in rs]):12.2f} "
              f"{100 * k / len(rs):9.0f}% {100 * a:6.0f}-{100 * b:.0f}% "
              f"{100 * np.mean([f['wiped'] for f in rs]):13.0f}%")
    if len(S) >= 30:
        x = np.array([f["x"] for f in S])
        yb = np.array([f["score_army"] > 0 for f in S], float)

        def fit(xx, yy):
            a, k = 0.0, 1.0
            for _ in range(60):          # Newton steps for a 2-parameter logit
                p = 1 / (1 + np.exp(-(a + k * xx)))
                w = p * (1 - p) + 1e-9
                g = np.array([(yy - p).sum(), ((yy - p) * xx).sum()])
                H = np.array([[w.sum(), (w * xx).sum()],
                              [(w * xx).sum(), (w * xx * xx).sum()]])
                H += 1e-6 * np.eye(2)
                da, dk = np.linalg.solve(H, g)
                a, k = a + da, k + dk
                if abs(da) + abs(dk) < 1e-8:
                    break
            return a, k
        a, k = fit(x, yb)
        groups = defaultdict(list)
        for f in S:
            groups[(f["run"], f["gid"])].append(f)
        rng = np.random.default_rng(RNG_SEED)
        keys = list(groups)
        bs = []
        for _ in range(1000):
            pick = rng.integers(0, len(keys), len(keys))
            rs = [r for i in pick for r in groups[keys[i]]]
            xx = np.array([r["x"] for r in rs])
            yy = np.array([r["score_army"] > 0 for r in rs], float)
            if 0 < yy.sum() < len(yy):
                bs.append(fit(xx, yy))
        bs = np.array(bs)
        klo, khi = np.percentile(bs[:, 1], [2.5, 97.5])
        alo, ahi = np.percentile(bs[:, 0], [2.5, 97.5])
        even = math.exp(-a / k) if abs(k) > 1e-6 else float("nan")
        print(f"    fitted P(win trade) = logistic({a:+.2f} + {k:.2f}·ln ratio); "
              f"steepness {k:.2f} [{klo:.2f}, {khi:.2f}] vs 2.5 assumed in "
              f"micro_eval;\n    offset {a:+.2f} [{alo:+.2f}, {ahi:+.2f}] vs 0 "
              f"assumed -> a coin-flip fight is at ratio {even:.2f}, not 1.00")
        br_m = np.mean([(f["win_p"] - (f["score_army"] > 0)) ** 2 for f in S])
        base = yb.mean()
        print(f"    Brier score of micro_eval's p: {br_m:.3f} (always saying "
              f"{base:.2f}: {base * (1 - base):.3f})")


# ── attacks: belief vs truth ────────────────────────────────────────────

def sec_attacks(attacks):
    print("\n── ATTACKS: what the bot believed when it launched " + "─" * 21)
    rows = [a for a in attacks if a["ratio_believed"] is not None
            and a["ratio_true"] is not None]
    if not rows:
        print("no launches with both a believed and a true ratio")
        return
    b = np.array([a["ratio_believed"] for a in rows])
    t = np.array([a["ratio_true"] for a in rows])
    print(f"{len(rows)} launches. believed = Lanchester ratio the gate used "
          f"(enemy = what scouts had seen);\ntrue = the same formula with every "
          f"enemy army unit alive in the replay at that moment.")
    print(f"  believed ratio: median {np.median(b):.2f} (p10 {np.percentile(b, 10):.2f}, "
          f"p90 {np.percentile(b, 90):.2f});  true ratio: median "
          f"{np.median(t):.2f} (p10 {np.percentile(t, 10):.2f}, p90 "
          f"{np.percentile(t, 90):.2f})")
    print(f"  believed/true: median {np.median(b / t):.1f}x; launches whose true "
          f"ratio was under 1.0: {sum(t < 1)} of {len(rows)}; under the 2.0 the "
          f"gate asks for: {sum(t < 2)} of {len(rows)}")
    print(f"\n  {'run':24s} {'strategy':15s} {'n':>3s} {'believed':>9s} "
          f"{'true':>6s} {'true<1':>7s} {'we lost':>8s} {'we killed':>10s} "
          f"{'ended by':s}")
    for run in sorted({a["run"] for a in rows}):
        for strat in sorted({a["strategy"] or "?" for a in rows if a["run"] == run}):
            rs = [a for a in rows if a["run"] == run and (a["strategy"] or "?") == strat]
            eb = Counter(a["ended_by"] for a in rs)
            print(f"  {run:24s} {strat:15s} {len(rs):3d} "
                  f"{np.median([a['ratio_believed'] for a in rs]):9.2f} "
                  f"{np.median([a['ratio_true'] for a in rs]):6.2f} "
                  f"{sum(a['ratio_true'] < 1 for a in rs):4d}/{len(rs):<3d}"
                  f"{np.median([a['us_lost'] for a in rs]):8.0f} "
                  f"{np.median([a['them_lost'] for a in rs]):10.0f}  {dict(eb)}")
    print("\n  result of the attack by its TRUE ratio (value in fights during "
          "the attack):")
    print(f"  {'true ratio':12s} {'n':>3s} {'net > 0':>8s} {'median net':>11s} "
          f"{'game won':>9s}")
    for lo, hi, nme in ((0, 0.75, "< 0.75"), (0.75, 1.0, "0.75 - 1"),
                        (1.0, 1.5, "1 - 1.5"), (1.5, 1e9, "> 1.5")):
        rs = [a for a in rows if lo <= a["ratio_true"] < hi]
        if not rs:
            continue
        net = np.array([a["them_lost"] - a["us_lost"] for a in rs])
        print(f"  {nme:12s} {len(rs):3d} {100 * np.mean(net > 0):7.0f}% "
              f"{np.median(net):11.0f} {100 * np.mean([a['win'] for a in rs]):8.0f}%")
    rho, p = ss.spearmanr(t, [a["them_lost"] - a["us_lost"] for a in rows])
    rho_b, p_b = ss.spearmanr(b, [a["them_lost"] - a["us_lost"] for a in rows])
    print(f"  Spearman of attack net value with the true ratio: {rho:+.2f} "
          f"(p={p:.3f}); with the believed ratio: {rho_b:+.2f} (p={p_b:.3f})")


# ── events: what followed each decision ─────────────────────────────────

def sec_events(events):
    print("\n── EVENTS: what happened right after each logged decision " + "─" * 14)
    print("army units that died (replay) in the 10 s before and the 10 / 30 s "
          "after the decision; medians\nper event, totals in brackets. 'share "
          "lost' = our deaths in the next 10 s / our army count then.")
    print(f"  {'decision':30s} {'n':>4s} {'us dead -10s':>13s} {'us dead +10s':>13s} "
          f"{'+30s':>6s} {'them dead +10s':>15s} {'+30s':>6s} {'share lost 10s':>15s}")
    groups = defaultdict(list)
    for e in events:
        if e["kind"] in ("strategy", "scan", "approach") and e["t"] < 1:
            continue
        groups[f"{e['kind']} {e['detail'] or ''}".strip()].append(e)
    for k, es in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(es) < 5:
            continue
        med = lambda c: np.median([e[c] or 0 for e in es])
        tot = lambda c: int(sum(e[c] or 0 for e in es))
        sh = [e["us_dead_post10"] / e["army"] for e in es if e.get("army")]
        print(f"  {k[:30]:30s} {len(es):4d} "
              f"{med('us_dead_pre10'):6.0f} [{tot('us_dead_pre10'):4d}] "
              f"{med('us_dead_post10'):6.0f} [{tot('us_dead_post10'):4d}] "
              f"{med('us_dead_post30'):6.0f} "
              f"{med('them_dead_post10'):8.0f} [{tot('them_dead_post10'):4d}] "
              f"{med('them_dead_post30'):6.0f} "
              + (f"{100 * np.median(sh):13.0f}%" if sh else f"{'-':>14s}"))
    ch = [e for e in events if e["kind"] == "cliff_guard" and e["detail"] == "charge"]
    po = [e for e in events if e["kind"] == "cliff_guard" and e["detail"] == "pullout"]
    if len(ch) >= 5 and len(po) >= 5:
        a = [e["us_dead_post10"] for e in ch]
        b = [e["us_dead_post10"] for e in po]
        ka = [e["them_dead_post10"] for e in ch]
        kb = [e["them_dead_post10"] for e in po]
        print(f"  cliff_guard charge vs pullout, our deaths in the next 10 s: "
              f"mean {np.mean(a):.1f} vs {np.mean(b):.1f} "
              f"(Mann-Whitney p {_p(ss.mannwhitneyu(a, b).pvalue)}); enemy "
              f"deaths mean {np.mean(ka):.1f} vs {np.mean(kb):.1f} "
              f"(p {_p(ss.mannwhitneyu(ka, kb).pvalue)})")
        sa = [e["us_dead_post10"] / e["army"] for e in ch if e.get("army")]
        sb = [e["us_dead_post10"] / e["army"] for e in po if e.get("army")]
        print(f"  as a share of the army present: mean {100 * np.mean(sa):.0f}% vs "
              f"{100 * np.mean(sb):.0f}% (p {_p(ss.mannwhitneyu(sa, sb).pvalue)}); "
              f"army size at the decision: median "
              f"{np.median([e['army'] for e in ch]):.0f} vs "
              f"{np.median([e['army'] for e in po]):.0f}")
        print("  (both follow the same trigger - our units hit from higher "
              "ground or by unseen attackers - so\n  this compares the two "
              "responses; the choice between them depends on believed strength)")


# ── entry ───────────────────────────────────────────────────────────────

def run(runs, opts):
    from .gamerec import load_table
    if not runs:
        raise SystemExit("usage: python -m mining.gamerec stats RUN [RUN ...]")
    sec = opts.get("section", "all")
    games = load_table(runs, "games")
    fights = load_table(runs, "fights")
    print(f"runs: {', '.join(runs)} | {len(games)} games, {len(fights)} fights "
          f"({sum(1 for f in fights if f['label'] != 'minor')} destroying >= 300 "
          f"resources)")
    if sec in ("all", "outcome"):
        sec_outcome(games, fights)
    if sec in ("all", "features"):
        sec_features(games, int(opts.get("top", 24)))
    if sec in ("all", "fights"):
        sec_fights(fights)
    if sec in ("all", "loss"):
        sec_loss(games, fights)
    if sec in ("all", "calib"):
        sec_calib(load_table(runs, "fragments"), fights)
    if sec in ("all", "attacks"):
        sec_attacks(load_table(runs, "attacks"))
    if sec in ("all", "events"):
        sec_events(load_table(runs, "events"))
