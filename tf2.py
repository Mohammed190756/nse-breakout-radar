"""
Long-term (monthly) and medium-term (weekly) breakout scans.

The same pattern detectors that run on daily candles are run on weekly and monthly candles, so a
"flat base" on the monthly chart is a multi-year base. On top of that, the monthly scan looks for the
biggest breakout of all: price pushing into its all-time high (or a 3-year-plus high) after a base of
at least a year.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import engine2 as E

E.PATTERN_WEIGHT.setdefault("All-time high breakout", 1.0)
E.PATTERN_WEIGHT.setdefault("Multi-year high breakout", 0.95)

STATUS = {"W": "Breakout this week", "M": "Breakout this month"}


def resample(full: pd.DataFrame, rule: str) -> pd.DataFrame:
    return full.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last",
                                    "Volume": "sum"}).dropna()


def _finish(r, d, rs_pct, tf):
    """Fill in the fields scan_stock adds, convert drawing indices to dates and rename the status."""
    last = d.iloc[-1]
    r.setdefault("score", E.score(r, d, rs_pct))
    r["close"] = float(last.Close)
    r["date"] = str(d.index[-1].date())
    r["vol_ratio"] = float(last.Volume / last.vol50) if last.vol50 > 0 else None
    r["above200"] = bool(last.Close > last.sma200) if np.isfinite(last.sma200) else None
    idx = d.index

    def dt(i):
        i = int(max(0, min(i, len(idx) - 1)))
        return str(idx[i].date())
    if r["lines"] and not isinstance(r["lines"][0][0][0], str):
        r["lines"] = [[(dt(p[0]), round(float(p[1]), 2)) for p in seg] for seg in r["lines"]]
    if r.get("start") is not None and not isinstance(r["start"], str):
        r["start"] = dt(r["start"])
    if r["status"] == "Breakout today":
        r["status"] = STATUS[tf]
    r["tf"] = tf
    return r


def ath_breakout(m: pd.DataFrame, rs_pct: float):
    """Monthly chart: close near (or just through) the all-time high, or a 3-year-plus high, after a 12-month+ base."""
    if len(m) < 24:
        return None
    d = E.prepare(m)
    h, l, c, n = d.High.values, d.Low.values, d.Close.values[-1], len(d)
    best = None
    for kind, lo_i in (("All-time high breakout", 0), ("Multi-year high breakout", max(0, n - 40))):
        prior = h[lo_i:n - 3]
        if len(prior) < 12:
            continue
        k = lo_i + int(prior.argmax())
        R = float(h[k])
        if n - 1 - k < 12 or not E._near(c, R) or h[-3:-1].max() > R * 1.005:   # the last two months stayed below it
            continue
        if h[-1] > R * 1.01 and c <= R:                  # poked above it this month but closed back below: wait
            continue
        base_low = float(l[k:].min())
        stop = float(l[-3:].min())
        years = (n - 1 - k) / 12
        s = E._setup(kind, R, stop, R - base_low, d,
                     [[(k, R), (n - 1, R)], [(k + int(np.argmin(l[k:])), base_low), (n - 1, base_low)]],
                     f"Price is pushing into its {'all-time' if kind.startswith('All') else 'multi-year'} high of "
                     f"{R:,.2f}, last reached {years:.1f} years ago — a {years:.1f}-year base, "
                     f"{(1 - base_low / R) * 100:.0f}% deep.", k)
        if s:
            s["score"] = E.score(s, d, rs_pct)
            if best is None or s["score"] > best["score"]:
                best = s
        if best:
            break                                       # an all-time high outranks a multi-year high
    return _finish(best, d, rs_pct, "M") if best else None


def scan_tf(candles: pd.DataFrame, rs_pct: float, tf: str):
    """Run the daily detectors on weekly ('W') or monthly ('M') candles."""
    dets = E.DETECTORS
    E.DETECTORS = [f for f in dets if f is not E.squeeze]     # a quiet month/week is not a major breakout
    try:
        r = E.scan_stock(candles, rs_pct=rs_pct, min_value_cr=0.0, min_price=0.0, min_bars=60 if tf == "W" else 36)
    finally:
        E.DETECTORS = dets
    if not r:
        return None
    if tf == "W" and r["pattern"] == "52-week high":
        r["pattern"] = "Multi-year high"            # 252 weekly bars = about five years
    d = E.prepare(candles.iloc[-400:])
    return _finish(r, d, rs_pct, tf)


def scan_long_medium(full: pd.DataFrame, rs_pct: float):
    """Returns (monthly setup or None, weekly setup or None) for one stock's full daily history."""
    m, w = resample(full, "ME"), resample(full, "W-FRI")
    cands = [x for x in (ath_breakout(m, rs_pct), scan_tf(m, rs_pct, "M") if len(m) >= 36 else None) if x]
    rm = max(cands, key=lambda x: x["score"]) if cands else None
    rw = scan_tf(w, rs_pct, "W") if len(w) >= 60 else None
    return rm, rw, m, w
