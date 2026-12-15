"""
Breakout pattern engine for daily OHLCV data (Indian equities).

Every detector looks at the most recent bars and returns a "setup" if the stock is
sitting just below a breakout level (or broke out on the latest bar). Each setup has:
  pattern, R (breakout level), entry, stop, target, height, lines (for drawing), notes

Only long (bullish) setups are scanned. Prices must be split-adjusted.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

NEAR_BELOW = 0.05     # close may be up to 5% below the breakout level
NEAR_ABOVE = 0.02     # ...or up to 2% above it (fresh breakout)
ENTRY_BUFFER = 0.003  # buy-stop 0.3% above the level
MAX_STOP = 0.10       # stops wider than 10% are capped
MAX_TARGET = 0.40     # measured moves capped at +40%

PATTERN_WEIGHT = {
    "Cup & handle": 1.00, "VCP (volatility contraction)": 1.00, "Ascending triangle": 0.95,
    "Bull flag": 0.92, "Pennant": 0.90, "Flat base / rectangle": 0.90,
    "Inverse head & shoulders": 0.85, "Double bottom": 0.80, "Falling wedge": 0.80,
    "Symmetrical triangle": 0.75, "Falling channel": 0.70, "Horizontal channel": 0.72,
    "Rising channel": 0.65, "52-week high": 0.78, "Multi-year high": 0.82,
    "Volatility squeeze (NR7/BB)": 0.60,
}


# ---------------------------------------------------------------- helpers
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).copy()
    d = d[(d.Close > 0) & (d.High > 0) & (d.Low > 0)]
    c = d.Close
    d["sma20"] = c.rolling(20).mean()
    d["sma50"] = c.rolling(50).mean()
    d["sma150"] = c.rolling(150).mean()
    d["sma200"] = c.rolling(200).mean()
    tr = pd.concat([d.High - d.Low, (d.High - c.shift()).abs(), (d.Low - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["vol10"] = d.Volume.rolling(10).mean()
    d["vol50"] = d.Volume.rolling(50).mean()
    sd = c.rolling(20).std()
    d["bbw"] = (4 * sd) / d.sma20
    d["value_cr"] = (c * d.Volume).rolling(20).mean() / 1e7
    return d


def swings(h: np.ndarray, l: np.ndarray, k: int = 3):
    """Fractal swing points: a high higher than k bars on each side (and vice versa)."""
    n = len(h)
    sh, sl = [], []
    for i in range(k, n - k):
        if h[i] == h[i - k:i + k + 1].max() and h[i] > h[i - k:i].max() * 0.9999:
            sh.append(i)
        if l[i] == l[i - k:i + k + 1].min() and l[i] < l[i - k:i].min() * 1.0001:
            sl.append(i)
    return np.array(sh, int), np.array(sl, int)


def fit(xs, ys):
    if len(xs) < 2:
        return None
    s, b = np.polyfit(xs, ys, 1)
    return float(s), float(b)


def _setup(pattern, R, stop, height, d, lines, notes="", start=None):
    c = d.Close.iloc[-1]
    entry = R * (1 + ENTRY_BUFFER)
    stop = float(stop)
    if not np.isfinite(stop) or stop >= entry:
        return None
    min_risk = max(1.2 * float(d.atr.iloc[-1]), 0.025 * entry)   # avoid stops inside normal noise
    if entry - stop < min_risk:
        stop = entry - min_risk
    if (entry - stop) / entry > MAX_STOP:
        stop = entry * (1 - MAX_STOP)
        notes = (notes + " Stop capped at 10% below entry.").strip()
    risk = entry - stop
    if height and height > 0:
        target = R + height
    else:
        target = entry + 2.5 * risk
    target = min(target, entry * (1 + MAX_TARGET))
    target = max(target, entry + 1.5 * risk)  # never below 1.5R
    dist = (R - c) / R
    status = "Breakout today" if c > R and d.Close.iloc[-2] <= R * 1.0001 else ("Broken out" if c > R else "Near breakout")
    return dict(pattern=pattern, R=float(R), entry=float(entry), stop=float(stop), target=float(target),
                dist=float(dist), rr=float((target - entry) / risk), risk_pct=float(risk / entry),
                status=status, lines=lines, notes=notes, start=start)


def _near(c, R):
    return R * (1 - NEAR_BELOW) <= c <= R * (1 + NEAR_ABOVE)


# ---------------------------------------------------------------- detectors
def flat_base(d):
    h, l, c = d.High.values, d.Low.values, d.Close.values[-1]
    n = len(d)
    best = None
    for W, maxdepth in ((15, 0.10), (25, 0.13), (40, 0.16), (60, 0.20)):
        if n < W + 2:
            break
        wh, wl = h[-W - 1:-1], l[-W - 1:-1]
        R = wh.max()
        depth = (R - wl.min()) / R
        if depth > maxdepth or not _near(c, R):
            continue
        touch = np.where(wh >= R * 0.985)[0]
        if len(touch) < 2 or touch[-1] - touch[0] < 5:
            continue
        lo = wl.min()
        i0 = n - W - 1
        best = _setup("Flat base / rectangle", R, lo, R - lo, d,
                      [[(i0, R), (n - 1, R)], [(i0, lo), (n - 1, lo)]],
                      f"{W}-day base, {depth*100:.0f}% deep, {len(touch)} touches of the top.", i0)
    return best


def triangles_wedges_channels(d):
    """Fits lines to swing highs and swing lows over 40/60/90 bars and classifies the shape."""
    h, l, c = d.High.values, d.Low.values, d.Close.values[-1]
    n = len(d)
    out = []
    for W in (40, 60, 90):
        if n < W + 5:
            break
        i0 = n - W
        sh, sl = swings(h[i0:], l[i0:], 3)
        if len(sh) < 2 or len(sl) < 2:
            continue
        sh, sl = sh + i0, sl + i0
        fh, fl = fit(sh, h[sh]), fit(sl, l[sl])
        if fh is None or fl is None:
            continue
        (sH, bH), (sL, bL) = fh, fl
        x = n - 1
        upper, lower = sH * x + bH, sL * x + bL
        if upper <= lower or not _near(c, upper) or c < lower:
            continue
        # quality: swing points should sit close to their lines
        errH = np.abs(h[sh] - (sH * sh + bH)).mean() / upper
        errL = np.abs(l[sl] - (sL * sl + bL)).mean() / upper
        if errH > 0.03 or errL > 0.04:
            continue
        px = c  # slopes in % of price per bar
        pH, pL = sH / px * 100, sL / px * 100
        width0 = (sH * i0 + bH) - (sL * i0 + bL)
        width1 = upper - lower
        lines = [[(i0, sH * i0 + bH), (x, upper)], [(i0, sL * i0 + bL), (x, lower)]]
        recent_low = l[-10:].min()
        stop = max(lower, recent_low) if lower < c else recent_low
        flatH = abs(pH) < 0.03
        if flatH and pL > 0.05 and width1 < width0 * 0.8:
            R = h[sh].max() if h[sh].max() >= upper * 0.98 else upper
            name = "Ascending triangle"
        elif pH < -0.03 and pL > 0.02 and width1 < width0 * 0.75:
            R, name = upper, "Symmetrical triangle"
        elif pH < -0.03 and pL < -0.01 and pL > pH and width1 < width0 * 0.75:
            R, name = upper, "Falling wedge"
        elif abs(pH - pL) < 0.06 and width1 > width0 * 0.7:
            R = upper
            name = "Falling channel" if pH < -0.04 else ("Rising channel" if pH > 0.04 else "Horizontal channel")
        else:
            continue
        if not _near(c, R):
            continue
        s = _setup(name, R, stop, width0, d, lines,
                   f"{W}-day pattern; {len(sh)} swing highs and {len(sl)} swing lows on the lines.", i0)
        if s:
            out.append(s)
    return out


def bull_flag(d):
    h, l, c = d.High.values, d.Low.values, d.Close.values[-1]
    n = len(d)
    if n < 60:
        return None
    seg = h[-22:-3]
    ip = n - 22 + int(np.argmax(seg))
    P = h[ip]
    j0 = max(0, ip - 25)
    i_low = j0 + int(np.argmin(l[j0:ip - 2])) if ip - 2 > j0 else None
    if i_low is None:
        return None
    L0 = l[i_low]
    pole = P / L0 - 1
    if pole < 0.15 or ip - i_low < 4 or ip - i_low > 25:
        return None
    flag_l = l[ip:].min()
    retr = (P - flag_l) / (P - L0)
    depth = (P - flag_l) / P
    nflag = n - 1 - ip
    if retr > 0.5 or depth > 0.15 or nflag < 3 or nflag > 15:
        return None
    xs = np.arange(ip, n)
    sH, bH = np.polyfit(xs, h[ip:], 1)
    sL, bL = np.polyfit(xs, l[ip:], 1)
    if sH / P * 100 > 0.15:          # a flag drifts sideways or down, not up
        return None
    upper = sH * (n - 1) + bH
    R = max(upper, h[-6:-1].max()) if sH > 0 else min(P, max(upper, h[-4:-1].max()))
    if not _near(c, R):
        return None
    name = "Pennant" if (sH < 0 and sL > 0) else "Bull flag"
    lines = [[(i_low, L0), (ip, P)], [(ip, sH * ip + bH), (n - 1, upper)], [(ip, sL * ip + bL), (n - 1, sL * (n - 1) + bL)]]
    return _setup(name, R, flag_l, P - L0, d, lines,
                  f"Pole +{pole*100:.0f}% in {ip-i_low} days, {nflag}-day flag retracing {retr*100:.0f}% of the pole.", i_low)


def cup_handle(d):
    h, l, c = d.High.values, d.Low.values, d.Close.values[-1]
    n = len(d)
    if n < 80:
        return None
    r = n - 26 + int(np.argmax(h[-26:-4]))          # right rim, handle 4-25 bars
    a0, a1 = max(0, r - 160), r - 30
    if a1 <= a0:
        return None
    lft = a0 + int(np.argmax(h[a0:a1]))
    HL, HR = h[lft], h[r]
    if not (0.93 * HL <= HR <= 1.05 * HL):
        return None
    b = lft + int(np.argmin(l[lft:r]))
    depth = (HL - l[b]) / HL
    pos = (b - lft) / (r - lft)
    if not (0.12 <= depth <= 0.40 and 0.2 <= pos <= 0.8):
        return None
    hl = l[r:].min()
    hdepth = (HR - hl) / HR
    mid = l[b] + (HL - l[b]) / 2
    if hdepth > 0.12 or hl < mid:
        return None
    R = HR
    if not _near(c, R):
        return None
    xs = np.arange(lft, r + 1)
    lines = [[(lft, HL), (n - 1, R)], [(b, l[b]), (b, l[b])]]
    return _setup("Cup & handle", R, hl, HL - l[b], d, lines,
                  f"{r-lft}-day cup, {depth*100:.0f}% deep; {n-1-r}-day handle, {hdepth*100:.0f}% deep.", lft)


def bottoms(d):
    """Double bottom and inverse head & shoulders (neckline breakout)."""
    h, l, c = d.High.values, d.Low.values, d.Close.values[-1]
    n = len(d)
    W = min(140, n - 6)
    i0 = n - W
    _, sl = swings(h[i0:], l[i0:], 5)
    sl = sl + i0
    out = []
    if len(sl) >= 3:
        for k in range(len(sl) - 3, -1, -1):
            a, m, b = sl[k], sl[k + 1], sl[k + 2]
            if n - 1 - b > 40:
                continue
            La, Lm, Lb = l[a], l[m], l[b]
            if Lm < La * 0.97 and Lm < Lb * 0.97 and abs(La / Lb - 1) < 0.06 and b - a >= 20:
                neck = max(h[a:m].max(), h[m:b].max())
                if neck > Lm * 1.10 and _near(c, neck):
                    s = _setup("Inverse head & shoulders", neck, Lb, neck - Lm, d,
                               [[(a, neck), (n - 1, neck)], [(a, La), (m, Lm)], [(m, Lm), (b, Lb)]],
                               "Three lows with the middle (head) the deepest; buy above the neckline.", a)
                    if s:
                        out.append(s)
                break
    if len(sl) >= 2:
        for k in range(len(sl) - 2, -1, -1):
            a, b = sl[k], sl[k + 1]
            if n - 1 - b > 40 or b - a < 15:
                continue
            if abs(l[b] / l[a] - 1) <= 0.04:
                neck = h[a:b + 1].max()
                if neck >= min(l[a], l[b]) * 1.10 and _near(c, neck):
                    s = _setup("Double bottom", neck, min(l[a], l[b]), neck - min(l[a], l[b]), d,
                               [[(a, neck), (n - 1, neck)], [(a, l[a]), (b, l[b])]],
                               f"Two lows {b-a} days apart within {abs(l[b]/l[a]-1)*100:.1f}% of each other.", a)
                    if s:
                        out.append(s)
            break
    return out


def vcp(d):
    h, l, c = d.High.values, d.Low.values, d.Close.values[-1]
    n = len(d)
    if n < 120:
        return None
    last = d.iloc[-1]
    if not (c > last.sma50 > last.sma150 > last.sma200):
        return None
    i0 = n - 100
    sh, sl = swings(h[i0:], l[i0:], 3)
    sh, sl = sh + i0, sl + i0
    depths, piv = [], []
    for s in sh:
        nxt = sl[sl > s]
        if len(nxt):
            depths.append((h[s] - l[nxt[0]]) / h[s]); piv.append((s, nxt[0]))
    if len(depths) < 3:
        return None
    dd = depths[-3:]
    if not (dd[0] > dd[1] > dd[2] and dd[1] <= dd[0] * 0.85 and dd[2] <= dd[1] * 0.85 and dd[2] <= 0.10):
        return None
    if last.vol10 > last.vol50 * 0.9:
        return None
    s_last, low_last = piv[-1]
    R = h[s_last:].max()
    if not _near(c, R):
        return None
    lines = [[(p[0], h[p[0]]), (p[1], l[p[1]])] for p in piv[-3:]] + [[(piv[-3][0], R), (n - 1, R)]]
    return _setup("VCP (volatility contraction)", R, l[low_last:].min(), None, d, lines,
                  "Pullbacks of " + " → ".join(f"{x*100:.0f}%" for x in dd) + "; volume drying up.", piv[-3][0])


def highs(d, ath_series_max=None):
    h, l, c = d.High.values, d.Low.values, d.Close.values[-1]
    n = len(d)
    if n < 200:
        return None
    R = h[-253:-1].max()
    if not _near(c, R):
        return None
    tight = (h[-10:].max() - l[-10:].min()) / c
    if tight > 0.10:
        return None
    ath = ath_series_max is not None and R >= ath_series_max * 0.999
    name = "Multi-year high" if ath else "52-week high"
    lo = l[-10:].min()
    return _setup(name, R, lo, None, d, [[(n - 253, R), (n - 1, R)]],
                  f"Within reach of the {'multi-year' if ath else '52-week'} high after a tight {tight*100:.0f}% 10-day range.", n - 60)


def squeeze(d):
    if len(d) < 140:
        return None
    last = d.iloc[-1]
    bbw = d.bbw.iloc[-126:]
    if last.bbw > bbw.quantile(0.10):
        return None
    h, l = d.High.values, d.Low.values
    nr7 = (h[-1] - l[-1]) <= (d.High - d.Low).iloc[-7:].min() + 1e-9
    inside = h[-1] <= h[-2] and l[-1] >= l[-2]
    if not (nr7 or inside):
        return None
    R = h[-10:].max()
    lo = l[-10:].min()
    c = d.Close.iloc[-1]
    if not _near(c, R):
        return None
    n = len(d)
    return _setup("Volatility squeeze (NR7/BB)", R, lo, None, d, [[(n - 10, R), (n - 1, R)], [(n - 10, lo), (n - 1, lo)]],
                  "Bollinger bands at a 6-month narrowest" + (" + NR7 day" if nr7 else " + inside day") + ".", n - 30)


DETECTORS = [flat_base, triangles_wedges_channels, bull_flag, cup_handle, bottoms, vcp, squeeze]


# ---------------------------------------------------------------- scoring
W_PATTERN, W_TESTS, W_BASE, W_VOL, W_TIGHT, W_ROOM, W_PROX, W_RR = 30, 10, 8, 15, 10, 10, 9, 8


def _base_start(setup, n):
    xs = [p[0] for seg in (setup.get("lines") or []) for p in seg if isinstance(p[0], (int, float, np.integer))]
    xs = [x for x in xs if 0 <= x < n]
    return int(min(xs)) if xs else max(0, n - 60)


def _touches(h, R, lo=0.985):
    """Number of separate times the highs came within 1.5% of the ceiling (clusters at least 3 bars apart)."""
    hit = np.where(h >= R * lo)[0]
    if not len(hit):
        return 0
    return int(1 + np.sum(np.diff(hit) > 3))


def _room(setup, hist):
    """Share of the move from entry to target that is free of old resistance (swing highs)."""
    e, t = setup["entry"], setup["target"]
    if hist is None or len(hist) < 30 or t <= e:
        return 1.0, None
    H = hist.High
    if H.max() <= e * 1.01:
        return 1.0, None                              # all-time high: clear sky
    peaks = H[(H == H.rolling(21, center=True, min_periods=5).max())]
    above = peaks[peaks > e * 1.01]
    if not len(above):
        return 1.0, None
    nr = float(above.min())
    return (1.0 if nr >= t else float(np.clip((nr - e) / (t - e), 0, 1))), nr


def score(setup, d, rs_pct=50.0, hist=None):
    """Breakout score 0-100, built from the chart itself (trend and relative strength are not used).
    Pattern 30, resistance tests 10, base length 8, volume 15, tightness 10, room to run 10, closeness 9, reward:risk 8."""
    last = d.iloc[-1]
    c = last.Close
    n = len(d)
    R = setup["R"]
    b0 = _base_start(setup, n)
    base = d.iloc[b0:max(b0 + 1, n - 1)]            # the pattern, excluding the latest bar
    # 1 pattern quality: reliability of the pattern type x how cleanly price respected the ceiling
    pw = PATTERN_WEIGHT.get(setup["pattern"], 0.7)
    viol = int((base.Close > R * 1.005).sum())
    clean = 1 - min(viol / max(3.0, 0.1 * len(base)), 1)
    pq = pw * (0.7 + 0.3 * clean)
    # 2 resistance tests
    k = _touches(base.High.values, R)
    tests = {0: 0.0, 1: 0.2, 2: 0.6, 3: 0.9}.get(k, 1.0)
    # 3 base length (bars of this chart)
    blen = len(base)
    basep = float(np.clip((blen - 5) / 45, 0, 1))
    # 4 volume: drying up during the pattern + more volume on up-bars than down-bars
    dry = float(np.clip(1.2 - last.vol10 / last.vol50, 0, 1)) if last.vol50 > 0 else 0.0
    up = base.Volume[base.Close >= base.Close.shift()].sum(); dn = base.Volume[base.Close < base.Close.shift()].sum()
    udr = float(up / dn) if dn > 0 else 2.0
    acc = float(np.clip((udr - 0.8) / 0.8, 0, 1))
    vol = 0.5 * dry + 0.5 * acc
    if setup["status"].startswith("Breakout") and last.vol50 > 0:
        vol = 1.0 if last.Volume > 1.5 * last.vol50 else (0.2 if last.Volume < last.vol50 else vol)
    # 5 tightness of the last 10 bars
    rng = (d.High.rolling(10).max() - d.Low.rolling(10).min()) / d.Close
    r10 = float(rng.iloc[-1]); typ = float(rng.iloc[-110:-10].median()) if n > 40 else np.nan
    tight = float(np.clip(1.5 - r10 / typ, 0, 1)) if np.isfinite(typ) and typ > 0 else 0.5   # vs this stock's normal range
    # 6 room to run: no old resistance between entry and target
    room, nr = _room(setup, hist if hist is not None else d)
    # 7 closeness to the breakout level, 8 reward : risk
    prox = 1 - min(abs(setup["dist"]) / NEAR_BELOW, 1)
    rr = float(np.clip((setup["rr"] - 1.5) / 2.0, 0, 1))
    parts = dict(pattern=W_PATTERN * pq, tests=W_TESTS * tests, base=W_BASE * basep, volume=W_VOL * vol,
                 tightness=W_TIGHT * tight, room=W_ROOM * room, closeness=W_PROX * prox, rr=W_RR * rr)
    setup["parts"] = {k_: round(float(v), 1) for k_, v in parts.items()}
    setup["f_tests"], setup["f_base"], setup["f_udr"] = k, blen, round(udr, 2)
    setup["f_resist"] = round(nr, 2) if nr else None
    return float(round(min(sum(parts.values()), 100), 1))


def scan_stock(df: pd.DataFrame, rs_pct: float = 50.0, min_value_cr: float = 2.0, min_price: float = 20.0,
               min_bars: int = 120):
    """Returns the best setup for one stock (dict) or None."""
    if df is None or len(df) < min_bars:
        return None
    ath = df.High.max()
    d = prepare(df.iloc[-400:])
    last = d.iloc[-1]
    if last.Close < min_price or not np.isfinite(last.value_cr) or last.value_cr < min_value_cr:
        return None
    cands = []
    for fn in DETECTORS:
        try:
            r = fn(d)
        except Exception:
            r = None
        if r is None:
            continue
        cands.extend(r if isinstance(r, list) else [r])
    try:
        r = highs(d, ath)
        if r:
            cands.append(r)
    except Exception:
        pass
    cands = [x for x in cands if x and x["rr"] >= 1.5]
    if not cands:
        return None
    for x in cands:
        x["score"] = score(x, d, rs_pct, hist=df)
    best = max(cands, key=lambda x: x["score"])
    best["also"] = sorted({x["pattern"] for x in cands} - {best["pattern"]})
    best["close"] = float(last.Close)
    best["date"] = str(d.index[-1].date())
    best["value_cr"] = float(last.value_cr)
    best["vol_ratio"] = float(last.Volume / last.vol50) if last.vol50 > 0 else None
    best["above200"] = bool(last.Close > last.sma200) if np.isfinite(last.sma200) else None
    # convert drawing indices to dates
    idx = d.index
    def dt(i):
        i = int(max(0, min(i, len(idx) - 1)))
        return str(idx[i].date())
    best["lines"] = [[(dt(p[0]), round(float(p[1]), 2)) for p in seg] for seg in best["lines"]]
    best["start"] = dt(best["start"]) if best.get("start") is not None else None
    return best


# ---------------------------------------------------------------- backtest helper
def simulate(df: pd.DataFrame, setup: dict, t: int, trigger_days: int = 5, hold_days: int = 30):
    """From bar t (the signal day), check whether the buy-stop triggers, then target vs stop."""
    fut = df.iloc[t + 1:t + 1 + trigger_days + hold_days]
    e, s, tg = setup["entry"], setup["stop"], setup["target"]
    trig = None
    for j in range(min(trigger_days, len(fut))):
        row = fut.iloc[j]
        if row.High >= e:
            trig = j
            break
    if trig is None:
        return "not triggered", 0.0
    fill = max(e, fut.iloc[trig].Open)
    for j in range(trig, len(fut)):
        row = fut.iloc[j]
        if row.Low <= s:
            return "stopped", (s - fill) / (fill - s) if fill > s else -1.0
        if row.High >= tg:
            return "target", (tg - fill) / (fill - s) if fill > s else 0.0
    last = fut.iloc[-1].Close if len(fut) else fill
    return "open", (last - fill) / (fill - s) if fill > s else 0.0
