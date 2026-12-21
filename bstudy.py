"""
Breakout study (new Model C): what happens to price, volume, trend and indicators before and at a breakout.

A "level" is a swing high (the highest high of 11 bars) that no daily close has yet cleared by 0.5% — an
untaken ceiling. Each day a stock closes 0-10% below its nearest such ceiling (made at least 10 bars ago),
that day is a candidate. The label is whether it closes at least 0.5% above that ceiling within the next
5 sessions (y5, used for ranking) and within 10 (y10, shown for information). Two extra files describe the events themselves:
  * events: every breakout (first close 0.5%+ above a ceiling) and every failed attempt (came within 2% of
    the ceiling, then fell 10% below it without breaking), with key measurements 20 days before to 20 after.

The same code is used by the daily scan (only the last day), so the live score sees exactly what the study saw.

    python bstudy.py --shard 0 --shards 24 --out bt4
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = 5            # swing high: highest of K bars each side
LOOK = 750       # ceilings older than ~3 years are dropped
MIN_AGE = 10     # a ceiling must be at least 10 bars old
MAX_DIST = 0.10  # candidate: close 0-10% below the ceiling (never above it)
BRK = 1.005      # breakout: close at least 0.5% above
HORIZON = 10     # labels need this many future sessions (ranked on 5, 10 shown for information)
KEYS = ["rsi14", "macd_n", "macd_hist_n", "adx14", "di_spread", "vol_vs_50", "vol10_vs_50", "obv_slope20",
        "bbw_pctile", "range10_vs_typ", "vs_sma50", "vs_sma200"]
OFFS = [-20, -10, -5, -3, -1, 0, 1, 3, 5, 10, 20]
EVENT_MIN_AGE = 20   # events: ceilings at least 20 bars old


def change_features(F):
    """How the indicators have been changing (the build-up), added to the level-free measurements."""
    G = pd.DataFrame(index=F.index)
    for k in ("rsi14", "adx14", "di_spread", "bbw_pctile", "obv_slope20", "vs_sma50", "range10_vs_typ"):
        G[f"d5_{k}"] = F[k] - F[k].shift(5)
        G[f"d10_{k}"] = F[k] - F[k].shift(10)
    G["d5_macd_hist_n"] = F.macd_hist_n - F.macd_hist_n.shift(5)
    G["d3_macd_hist_n"] = F.macd_hist_n - F.macd_hist_n.shift(3)
    G["vol3_vs_50"] = F.vol_vs_50.rolling(3).mean()
    G["vol_trend"] = F.vol_vs_50.rolling(3).mean() / F.vol10_vs_50
    G["rsi_max10"] = F.rsi14.rolling(10).max()
    G["macd_cross_up"] = ((F.macd_hist_n > 0) & (F.macd_hist_n.shift(5) <= 0)).astype("float32")
    return G.astype("float32")


def scan_levels(h, l, c, t0=0, events=True):
    """Walks the bars once. Returns (candidates, breakout events, failed attempts).
    candidates: list of (t, P, pivot_index, next_ceiling_above or nan) for t >= t0."""
    n = len(c)
    active = []                       # [P, i, approach_peak_day or -1]
    cands, brk, fail = [], [], []
    for t in range(n):
        i = t - K
        if i >= K:
            w = h[i - K:i + K + 1]
            if h[i] >= w.max() and h[i] > h[i - K:i].max():
                if not any(abs(a[0] / h[i] - 1) < 0.005 and a[1] < i for a in active):
                    active.append([h[i], i, -1])
        ct = c[t]
        keep, taken = [], None
        for a in active:
            P, pi, ap = a
            if t - pi > LOOK:
                continue
            if pi < t and ct >= P * BRK:
                if t - pi >= MIN_AGE and (taken is None or P > taken[0]):
                    taken = (P, pi)
                continue
            if events and pi < t:
                if ct >= P * 0.98 and (ap < 0 or ct >= c[ap]):
                    a[2] = t
                elif ap >= 0 and ct < P * (1 - MAX_DIST):
                    if ap - pi >= MIN_AGE:
                        fail.append((ap, P, pi))
                    a[2] = -1
            keep.append(a)
        active = keep
        if taken is not None and events:
            brk.append((t, taken[0], taken[1]))
        if t >= t0:
            above = sorted(a[0] for a in active if a[1] < t and t - a[1] >= MIN_AGE)
            if above:
                P = above[0]
                if P * (1 - MAX_DIST) <= ct < P:          # strictly below the ceiling
                    pi = next(a[1] for a in active if a[0] == P)
                    nxt = next((x for x in above[1:] if x > P * 1.005), np.nan)
                    cands.append((t, P, pi, nxt))
    return cands, brk, fail


def level_features(h, l, c, t, P, pi, nxt):
    """Measurements of the ceiling itself and how price is behaving under it."""
    seg_h, seg_l, seg_c = h[pi:t + 1], l[pi:t + 1], c[pi:t + 1]
    hit = np.where(seg_h >= P * 0.985)[0]
    touches = int(1 + np.sum(np.diff(hit) > 3)) if len(hit) else 1
    base_low = float(seg_l.min())
    lo10 = float(l[max(0, t - 9):t + 1].min())
    last_touch = int(t - pi - hit[-1]) if len(hit) else t - pi
    near20 = int((c[max(0, t - 19):t + 1] >= P * 0.98).sum())
    hi252 = float(h[max(0, t - 251):t].max()) if t > 0 else P
    return dict(dist=float(P / c[t] - 1), level_age=int(t - pi), touches=touches,
                base_depth=float(1 - base_low / P), lows_rise=float(lo10 / base_low - 1) if base_low > 0 else np.nan,
                last_touch_bars=last_touch, closes_near20=near20, level_is_hi252=float(P >= hi252 * 0.995),
                next_gap=float(nxt / P - 1) if np.isfinite(nxt) else np.nan,
                close_vs_5=float(c[t] / c[max(0, t - 5)] - 1), base_low=base_low)


def stock_rows(df, FE, t0, sample=None, rng=None):
    """Candidate rows (with labels when the future is known) for one stock."""
    h, l, c = df.High.values, df.Low.values, df.Close.values
    cands, brk, fail = scan_levels(h, l, c, t0=t0, events=sample is not None)
    n = len(c)
    rows = []
    for t, P, pi, nxt in cands:
        rec = level_features(h, l, c, t, P, pi, nxt)
        rec["t"], rec["P"], rec["pivot_t"] = t, float(P), int(pi)
        if sample is not None:
            if t + HORIZON >= n:
                continue
            fut = c[t + 1:t + 1 + HORIZON]
            rec["y1"] = float(fut[:1].max() >= P * BRK)
            rec["y3"] = float(fut[:3].max() >= P * BRK)
            rec["y5"] = float(fut[:5].max() >= P * BRK) if len(fut) >= 5 else np.nan
            rec["y10"] = float(fut.max() >= P * BRK) if len(fut) >= 10 else np.nan
            if rng.random() > sample:            # neighbouring days are near-copies: a random share is enough
                continue
        rows.append(rec)
    return rows, brk, fail


def live_level(df):
    """The ceiling a stock is sitting under at its last close (None if it is not 0-10% below one)."""
    h, l, c = df.High.values, df.Low.values, df.Close.values
    n = len(c)
    cands, _, _ = scan_levels(h, l, c, t0=n - 1, events=False)
    if not cands or cands[-1][0] != n - 1:
        return None
    t, P, pi, nxt = cands[-1]
    rec = level_features(h, l, c, t, P, pi, nxt)
    rec.update(P=float(P), pivot_t=int(pi))
    return rec


LEVEL_COLS = ["dist", "level_age", "touches", "base_depth", "lows_rise", "last_touch_bars", "closes_near20",
              "level_is_hi252", "next_gap", "close_vs_5"]
DROP = {"P", "pivot_t", "base_low", "y1", "y3", "y5", "y10", "symbol", "exch", "date", "year", "price", "w"}


def run_shard(k, n, out, start_year=2000, sample=0.12, ev_sample=0.25):
    import run_daily as RD
    import backtest2 as B2
    os.makedirs(out, exist_ok=True)
    uni = RD.load_universe()
    mine = uni.iloc[k::n]
    exch = dict(zip(uni.symbol, uni.exch))
    MK = B2.market()
    rng = np.random.default_rng(k)
    rows, ev = [], []
    for m, (s, df) in enumerate(RD.download_full(mine)):
        if len(df) < 300:
            continue
        try:
            F = B2.features(df)
            F = F.join(change_features(F))
            if MK is not None:
                F = F.join(MK.reindex(df.index, method="ffill"))
        except Exception as e:
            print("features failed", s, e); continue
        val = ((df.Close * df.Volume).rolling(20).mean() / 1e7).values
        yrs = df.index.year.values
        t0 = int(np.searchsorted(yrs, start_year))
        t0 = max(t0, 260)
        try:
            R_, brk, fail = stock_rows(df, F, t0, sample=sample, rng=rng)
        except Exception as e:
            print("levels failed", s, e); continue
        FV = F.values; cols = list(F.columns)
        for r in R_:
            t = r.pop("t")
            r.update(symbol=s, exch=exch.get(s, "NSE"), date=str(df.index[t].date()), year=int(yrs[t]),
                     price=float(df.Close.iloc[t]), value_cr=float(val[t]) if np.isfinite(val[t]) else 0.0)
            r.update({cname: FV[t, j] for j, cname in enumerate(cols)})
            rows.append(r)
        ki = [cols.index(x) for x in KEYS]
        cl = df.Close.values
        for kind, lst in (("breakout", brk), ("failed", fail)):
            for t, P, pi in lst:
                if yrs[t] < start_year or t - pi < EVENT_MIN_AGE or rng.random() > ev_sample:
                    continue
                e = dict(symbol=s, date=str(df.index[t].date()), year=int(yrs[t]), kind=kind, P=float(P),
                         level_age=int(t - pi), value_cr=float(val[t]) if np.isfinite(val[t]) else 0.0)
                for o in OFFS:
                    j = t + o
                    ok = 0 <= j < len(cl)
                    e[f"px@{o}"] = float(cl[j] / P - 1) if ok else np.nan
                    for x, xi in zip(KEYS, ki):
                        e[f"{x}@{o}"] = float(FV[j, xi]) if ok else np.nan
                ev.append(e)
        if m % 25 == 0:
            print(f"shard {k}: {m} stocks, {len(rows)} rows, {len(ev)} events", flush=True)
    D = pd.DataFrame(rows)
    for c_ in D.columns:
        if D[c_].dtype == "float64":
            D[c_] = D[c_].astype("float32")
    D.to_parquet(os.path.join(out, f"rows_{k:02d}.parquet"), index=False, compression="zstd")
    Ev = pd.DataFrame(ev)
    for c_ in Ev.columns:
        if Ev[c_].dtype == "float64":
            Ev[c_] = Ev[c_].astype("float32")
    Ev.to_parquet(os.path.join(out, f"events_{k:02d}.parquet"), index=False, compression="zstd")
    print("shard", k, "done:", len(D), "rows", len(Ev), "events")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=24)
    ap.add_argument("--out", default="bt4")
    a = ap.parse_args()
    run_shard(a.shard, a.shards, a.out)
