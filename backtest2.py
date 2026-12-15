"""
Breakout research back-test over the whole Indian market (daily, weekly and monthly charts).

Every stock's full price history is replayed. On each test date the scanner sees the chart exactly as it was
that day (weekly and monthly candles are rebuilt from data up to that day, so there is no look-ahead).
Every live setup (near breakout or breaking out) is recorded with:
  * all 8 score parts, so Model A (8 factors) and Model B (chart pattern only) can be scored afterwards;
  * about 50 measurements of price, volume, indicators and the market at that moment, for Model C
    (a machine-learned model trained on early years and tested on later years);
  * what happened next: the trade is simulated with the app's rules (buy-stop at entry, then target vs stop
    until the time limit), with 0.25% round-trip costs and gap-through stops filled at the open.

    python backtest2.py --shard 0 --shards 24 --out bt2
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine2 as E
import tf2 as TF
import run_daily as RD

COST = 0.0025
RULES = {"D": (5, 5, 30), "W": (5, 10, 90), "M": (21, 21, 250)}   # test every n days, trigger window, max hold
LIVE = ("Near breakout", "Breakout today", "Breakout this week", "Breakout this month")


def simulate(df, setup, t, trigger_days, hold_days):
    fut = df.iloc[t + 1:t + 1 + trigger_days + hold_days]
    e, s, tg = setup["entry"], setup["stop"], setup["target"]
    trig = None
    for j in range(min(trigger_days, len(fut))):
        if fut.High.iloc[j] >= e:
            trig = j; break
    if trig is None:
        return "not triggered", 0.0, 0, np.nan
    fill = max(e, float(fut.Open.iloc[trig]))
    if fill <= s:
        return "not triggered", 0.0, 0, np.nan
    risk = fill - s
    cost = COST * fill / risk
    end = min(len(fut), trig + hold_days)
    for j in range(trig, end):
        o, h, l = fut.Open.iloc[j], fut.High.iloc[j], fut.Low.iloc[j]
        if l <= s:
            px = min(s, o) if j > trig else s
            return "stopped", (px - fill) / risk - cost, j - trig + 1, px / fill - 1 - COST
        if h >= tg:
            px = max(tg, o) if j > trig else tg
            return "target", (px - fill) / risk - cost, j - trig + 1, px / fill - 1 - COST
    if end <= trig:
        return "open", 0.0, 0, np.nan
    last = float(fut.Close.iloc[end - 1])
    return ("time exit" if end - trig >= hold_days else "open"), (last - fill) / risk - cost, end - trig, last / fill - 1 - COST


# ---------------------------------------------------------------- features (computed once per stock, read at day t)
def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _adx(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=h.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(mdm, index=h.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi - mdi, atr


def features(df):
    o, h, l, c, v = df.Open, df.High, df.Low, df.Close, df.Volume
    F = pd.DataFrame(index=df.index)
    for k in (5, 21, 63, 126, 252):
        F[f"ret_{k}"] = c / c.shift(k) - 1
    ath, atl = h.cummax(), l.cummin()
    F["from_ath"] = c / ath - 1; F["from_atl"] = c / atl - 1
    F["from_hi52"] = c / h.rolling(252, min_periods=20).max() - 1
    F["from_lo52"] = c / l.rolling(252, min_periods=20).min() - 1
    F["age_years"] = np.arange(len(df)) / 252.0
    F["log_price"] = np.log10(c)
    for k in (20, 50, 200):
        sma = c.rolling(k).mean()
        F[f"vs_sma{k}"] = c / sma - 1
        F[f"slope_sma{k}"] = sma / sma.shift(20) - 1
    F["rsi14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26; sig = macd.ewm(span=9, adjust=False).mean()
    F["macd_n"] = macd / c; F["macd_hist_n"] = (macd - sig) / c
    adx, di, atr = _adx(h, l, c)
    F["adx14"] = adx; F["di_spread"] = di; F["atr_pct"] = atr / c
    sd = c.rolling(20).std(); bbw = 4 * sd / c.rolling(20).mean()
    F["bbw"] = bbw; F["bbw_pctile"] = bbw.rolling(126, min_periods=40).rank(pct=True)
    rng10 = (h.rolling(10).max() - l.rolling(10).min()) / c
    F["range10"] = rng10; F["range10_vs_typ"] = rng10 / rng10.rolling(100, min_periods=30).median()
    F["vol_vs_50"] = v / v.rolling(50).mean(); F["vol10_vs_50"] = v.rolling(10).mean() / v.rolling(50).mean()
    upv = v.where(c >= c.shift(), 0.0).rolling(50).sum(); dnv = v.where(c < c.shift(), 0.0).rolling(50).sum()
    F["updown_vol50"] = upv / dnv.replace(0, np.nan)
    F["log_turnover_cr"] = np.log10(((c * v).rolling(20).mean() / 1e7).clip(lower=1e-4))
    F["zero_vol_days20"] = (v <= 0).rolling(20).sum()
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    F["obv_slope20"] = (obv - obv.shift(20)) / v.rolling(20).sum().replace(0, np.nan)
    hl = (h - l).replace(0, np.nan)
    F["close_in_range"] = (c - l) / hl; F["body_pct"] = (c - o) / o; F["gap_pct"] = o / c.shift() - 1
    F["up_days20"] = (c > c.shift()).rolling(20).mean()
    F["max_dd63"] = c / c.rolling(63).max() - 1
    return F.astype("float32")


def market():
    """Sensex history (longest Indian index series on Yahoo) for market-condition features."""
    try:
        import yfinance as yf
        m = yf.download("^BSESN", period="max", auto_adjust=True, progress=False)
        if isinstance(m.columns, pd.MultiIndex):
            m.columns = m.columns.get_level_values(0)
        c = m["Close"].dropna()
        M = pd.DataFrame(index=c.index)
        M["mkt_vs_sma50"] = c / c.rolling(50).mean() - 1
        M["mkt_vs_sma200"] = c / c.rolling(200).mean() - 1
        M["mkt_ret21"] = c / c.shift(21) - 1; M["mkt_ret63"] = c / c.shift(63) - 1
        M["mkt_vol21"] = np.log(c).diff().rolling(21).std() * np.sqrt(252)
        return M.astype("float32")
    except Exception as e:
        print("market data unavailable:", e)
        return None


def run_shard(k, n, out):
    os.makedirs(out, exist_ok=True)
    uni = RD.load_universe()
    mine = uni.iloc[k::n]
    exch = dict(zip(uni.symbol, uni.exch))
    MK = market()
    full = dict(RD.download_full(mine))
    print("shard", k, "stocks with data:", len(full), flush=True)
    rows = []
    for m, (s, df) in enumerate(full.items()):
        nb = len(df)
        if nb < 300:
            continue
        df = df.copy()
        df["value_cr"] = (df.Close * df.Volume).rolling(20).mean() / 1e7
        try:
            FE = features(df)
        except Exception as e:
            print("features failed", s, e); continue
        if MK is not None:
            FE = FE.join(MK.reindex(df.index, method="ffill"))
        seen = {}
        for t in range(260, nb - 30):
            day = df.index[t]
            for tf in ("D", "W", "M"):
                step, trig_d, hold = RULES[tf]
                if (t - 260) % step or (tf == "M" and nb - t < 60):
                    continue
                try:
                    hist = df.iloc[:t + 1]
                    if tf == "D":
                        r = E.scan_stock(hist, min_value_cr=0.0, min_price=0.0)
                    elif tf == "W":
                        w = TF.resample(hist, "W-FRI")
                        r = TF.scan_tf(w, 50.0, "W") if len(w) >= 60 else None
                    else:
                        mo = TF.resample(hist, "ME")
                        c = [x for x in (TF.ath_breakout(mo, 50.0), TF.scan_tf(mo, 50.0, "M") if len(mo) >= 36 else None) if x]
                        r = max(c, key=lambda x: x["score"]) if c else None
                except Exception:
                    r = None
                if not r or r["status"] not in LIVE:
                    continue
                key = (tf, r["pattern"], round(r["R"], 1))
                if key in seen and t - seen[key] < {"D": 25, "W": 60, "M": 250}[tf]:
                    continue
                seen[key] = t
                res = simulate(df, r, t, trig_d, hold)
                p = r.get("parts") or {}
                rec = dict(symbol=s, exch=exch.get(s, "NSE"), date=str(day.date()), year=day.year, tf=tf,
                           pattern=r["pattern"], status=r["status"],
                           **{f"p_{a}": p.get(a) for a in ("pattern", "tests", "base", "volume", "tightness", "room", "closeness", "rr")},
                           scoreA=round(float(sum(p.values())), 1) if p else None,
                           scoreB=round(100 * p.get("pattern", 0) / E.W_PATTERN, 1) if p else None,
                           f_tests=r.get("f_tests"), f_base=r.get("f_base"), f_udr=r.get("f_udr"),
                           rr=round(r["rr"], 3), dist=round(r["dist"], 4), risk_pct=round(r["risk_pct"], 4),
                           target_pct=round(r["target"] / r["entry"] - 1, 4),
                           value_cr=round(float(df.value_cr.iloc[t]) if pd.notna(df.value_cr.iloc[t]) else 0.0, 3),
                           price=round(float(df.Close.iloc[t]), 2),
                           result=res[0], R=round(float(res[1]), 3), days=res[2], ret=res[3])
                rec.update({c_: (None if pd.isna(x) else round(float(x), 5)) for c_, x in FE.iloc[t].items()})
                rows.append(rec)
        if m % 25 == 0:
            print(f"shard {k}: {m}/{len(full)} stocks, {len(rows)} setups", flush=True)
    D = pd.DataFrame(rows)
    D.to_parquet(os.path.join(out, f"shard_{k:02d}.parquet"), index=False, compression="zstd")
    print("shard", k, "done:", len(D), "setups")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=24)
    ap.add_argument("--out", default="bt2")
    a = ap.parse_args()
    run_shard(a.shard, a.shards, a.out)
