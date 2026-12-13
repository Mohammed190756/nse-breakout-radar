"""
Daily breakout scan for NSE equities.

Run after the market closes (GitHub Actions does this on weekdays at ~18:00 IST):
    python scanner/run_daily.py --out docs/data

Writes:
    docs/data/latest.json            today's top picks (with chart data) + watchlist
    docs/data/history.json           every past pick and how it played out
    docs/data/picks/YYYY-MM-DD.json  archive of each day's picks
    docs/data/all_setups.csv         every setup found today (for research)
"""
from __future__ import annotations
import argparse, io, json, os, sys, time, datetime as dt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
UNIVERSE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "universe.csv")


# ------------------------------------------------------------------ data
def load_universe() -> pd.DataFrame:
    """NSE equity list; falls back to the copy saved in the repo."""
    try:
        import requests
        url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        u = pd.read_csv(io.StringIO(r.text))
        u.columns = [c.strip() for c in u.columns]
        u = u[u["SERIES"].isin(["EQ", "BE"])][["SYMBOL", "NAME OF COMPANY"]]
        u.columns = ["symbol", "name"]
        if len(u) > 1500:
            u.to_csv(UNIVERSE_FILE, index=False)
            return u
    except Exception as e:
        print("NSE list download failed, using saved universe:", e)
    return pd.read_csv(UNIVERSE_FILE)


def download(symbols, period="3y", chunk=80, pause=2.0):
    import yfinance as yf
    out = {}
    tick = [s + ".NS" for s in symbols]
    for i in range(0, len(tick), chunk):
        part = tick[i:i + chunk]
        for attempt in range(3):
            try:
                data = yf.download(part, period=period, interval="1d", group_by="ticker", auto_adjust=False,
                                   threads=True, progress=False)
                break
            except Exception as e:
                print("retry", i, e); time.sleep(5 * (attempt + 1)); data = None
        if data is None or data.empty:
            continue
        for t in part:
            try:
                df = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df = df[(df.Volume > 0) & (df.Close > 0)]
                if len(df) >= 120:
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    out[t[:-3]] = df
            except Exception:
                pass
        print(f"downloaded {min(i+chunk, len(tick))}/{len(tick)}  ok={len(out)}", flush=True)
        time.sleep(pause)
    return out


# ------------------------------------------------------------------ all-time / 52-week levels
def extremes(sym, df3y, hist=None):
    """All-time and 52-week high/low for one stock (obvious bad ticks removed)."""
    def clean(x):
        med = x.Close.rolling(11, center=True, min_periods=1).median()
        return x[(x.High <= med * 1.5) & (x.Low >= med * 0.5)]
    h = hist if hist is not None and len(hist) >= 200 else df3y[["High", "Low", "Close"]]
    h = clean(h)
    y = clean(df3y[["High", "Low", "Close"]].iloc[-252:])
    hi52, lo52 = float(y.High.max()), float(y.Low.min())
    ath, atl = max(float(h.High.max()), hi52), min(float(h.Low.min()), lo52)
    return dict(ath=round(ath, 2), ath_date=str(h.High.idxmax().date()), atl=round(atl, 2),
                atl_date=str(h.Low.idxmin().date()), hi52=round(hi52, 2), lo52=round(lo52, 2),
                since=str(h.index[0].date()))


def max_history(symbols, chunk=40):
    """Full price history (for all-time high/low) of the given symbols."""
    out = {}
    try:
        import yfinance as yf
    except Exception:
        return out
    for i in range(0, len(symbols), chunk):
        part = [x + ".NS" for x in symbols[i:i + chunk]]
        try:
            mx = yf.download(part, period="max", interval="1d", group_by="ticker", auto_adjust=False,
                             threads=True, progress=False)
        except Exception as e:
            print("max history failed", e); continue
        for t in part:
            try:
                h = mx[t] if isinstance(mx.columns, pd.MultiIndex) else mx
                h = h[["High", "Low", "Close"]].dropna()
                h = h[(h.Close > 0) & (h.Low > 0)]
                h.index = pd.to_datetime(h.index).tz_localize(None)
                out[t[:-3]] = h
            except Exception:
                pass
    return out


# ------------------------------------------------------------------ outcomes of past picks
def update_history(hist: list, data: dict) -> list:
    for p in hist:
        if p.get("result") in ("target", "stopped", "expired", "not triggered"):
            continue
        df = data.get(p["symbol"])
        if df is None:
            continue
        fut = df[df.index > pd.Timestamp(p["date"])]
        if fut.empty:
            continue
        e, s, tg = p["entry"], p["stop"], p["target"]
        trig = None
        for j in range(min(5, len(fut))):
            if fut.High.iloc[j] >= e:
                trig = j; break
        if trig is None:
            p["result"] = "not triggered" if len(fut) >= 5 else "waiting"
            continue
        fill = max(e, float(fut.Open.iloc[trig]))
        p["triggered_on"] = str(fut.index[trig].date()); p["fill"] = round(fill, 2)
        res, exitp = "open", float(fut.Close.iloc[-1])
        for j in range(trig, len(fut)):
            if fut.Low.iloc[j] <= s:
                res, exitp = "stopped", s; break
            if fut.High.iloc[j] >= tg:
                res, exitp = "target", tg; break
        if res == "open" and len(fut) - trig > 30:
            res = "expired"
        p["result"] = res
        p["last"] = round(exitp, 2)
        p["r_multiple"] = round((exitp - fill) / (fill - s), 2) if fill > s else 0
        p["return_pct"] = round((exitp / fill - 1) * 100, 2)
    return hist


def stats(hist):
    t = [p for p in hist if p.get("result") in ("target", "stopped", "open", "expired")]
    closed = [p for p in t if p["result"] in ("target", "stopped", "expired")]
    if not t:
        return {}
    return dict(signals=len(hist), triggered=len(t), closed=len(closed),
                target_hits=sum(p["result"] == "target" for p in t),
                stopped=sum(p["result"] == "stopped" for p in t),
                win_rate=round(100 * sum(p["result"] == "target" for p in closed) / len(closed), 1) if closed else None,
                avg_r=round(float(np.mean([p.get("r_multiple", 0) for p in t])), 2))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/data")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-value-cr", type=float, default=5.0, help="min 20-day avg traded value for picks (Rs crore)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="scan only first N symbols (testing)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "picks"), exist_ok=True)

    uni = load_universe()
    if a.limit:
        uni = uni.head(a.limit)
    names = dict(zip(uni.symbol, uni.name))
    data = download(list(uni.symbol))
    if not data:
        sys.exit("no data downloaded")
    asof = max(df.index[-1] for df in data.values())
    data = {k: v for k, v in data.items() if v.index[-1] >= asof - pd.Timedelta(days=5)}

    latest_path = os.path.join(a.out, "latest.json")
    if os.path.exists(latest_path) and not a.force:
        prev = json.load(open(latest_path))
        if prev.get("asof") == str(asof.date()):
            print("No new trading session since last run (holiday?) — nothing to do.")
            return

    # market regime
    regime = {}
    try:
        import yfinance as yf
        n = yf.download("^NSEI", period="2y", progress=False, auto_adjust=False)
        nc = n["Close"].squeeze().dropna()
        regime = dict(nifty=round(float(nc.iloc[-1]), 1), above50=bool(nc.iloc[-1] > nc.rolling(50).mean().iloc[-1]),
                      above200=bool(nc.iloc[-1] > nc.rolling(200).mean().iloc[-1]),
                      chg1d=round(float(nc.iloc[-1] / nc.iloc[-2] - 1) * 100, 2))
        regime["label"] = ("Uptrend — breakouts work best" if regime["above50"] and regime["above200"]
                           else "Mixed — take only the strongest setups" if regime["above200"]
                           else "Downtrend — reduce size, many breakouts fail")
    except Exception as e:
        print("Nifty download failed:", e)

    # relative strength (6-month return percentile)
    r6 = {s: df.Close.iloc[-1] / df.Close.iloc[-min(126, len(df) - 1)] - 1 for s, df in data.items()}
    rs = pd.Series(r6).rank(pct=True) * 100

    setups = []
    for s, df in data.items():
        try:
            r = E.scan_stock(df, rs_pct=float(rs.get(s, 50)), min_value_cr=1.0)
        except Exception as e:
            r = None
        if r:
            r["symbol"] = s; r["name"] = names.get(s, s); r["rs"] = round(float(rs.get(s, 50)), 0)
            setups.append(r)
    print("setups found:", len(setups))
    if not setups:
        sys.exit("no setups")
    S = pd.DataFrame(setups).sort_values("score", ascending=False)
    S.drop(columns=["lines"]).to_csv(os.path.join(a.out, "all_setups.csv"), index=False)

    elig = S[(S.status.isin(["Near breakout", "Breakout today"])) & (S.value_cr >= a.min_value_cr) & (S.rr >= 2.0)
             & (S.dist <= 0.03)]
    # ---- 20 picks in 5 groups: 3 each 20-30% from the all-time high / 52-week high / all-time low /
    #      52-week low, the rest from the middle range (empty slots are filled from the middle range)
    hist = max_history(list(elig.symbol))
    LV = {}
    for s_ in elig.symbol:
        try:
            LV[s_] = extremes(s_, data[s_], hist.get(s_))
        except Exception as e:
            print("levels failed", s_, e)
    G_ATH, G_H52, G_ATL, G_L52, G_MID = ("20–30% below all-time high", "20–30% below 52-week high",
                                         "20–30% above all-time low", "20–30% above 52-week low", "Middle range")
    BANDS = [("atl", G_ATL), ("lo52", G_L52), ("ath", G_ATH), ("hi52", G_H52)]   # scarcest groups first

    def in_band(s_, key):
        if s_ not in LV:
            return False
        c, v = float(data[s_].Close.iloc[-1]), LV[s_][key]
        x = c / v - 1 if key in ("atl", "lo52") else 1 - c / v
        return 0.20 <= x <= 0.30

    grp = {}
    for key, label in BANDS:
        for s_ in elig.symbol:
            if sum(v == label for v in grp.values()) >= 3:
                break
            if s_ not in grp and in_band(s_, key):
                grp[s_] = label
    banded = {s_ for s_ in elig.symbol if any(in_band(s_, k) for k, _ in BANDS)}
    for s_ in elig.symbol:                                  # middle range
        if len(grp) >= a.top:
            break
        if s_ not in grp and s_ not in banded:
            grp[s_] = G_MID
    for s_ in elig.symbol:                                  # still short: best of the rest
        if len(grp) >= a.top:
            break
        if s_ not in grp:
            grp[s_] = G_MID
    ORDER = [G_ATH, G_H52, G_ATL, G_L52, G_MID]
    picks = elig[elig.symbol.isin(list(grp))].copy()
    picks["group"] = picks.symbol.map(grp)
    picks["g_order"] = picks.group.map(ORDER.index)
    picks = picks.sort_values(["g_order", "score"], ascending=[True, False])
    print("groups:", picks.group.value_counts().to_dict())
    watch = S[~S.symbol.isin(picks.symbol)].head(40)

    def chart_data(sym, n=180):
        df = E.prepare(data[sym].iloc[-400:]).iloc[-n:]
        return dict(t=[str(i.date()) for i in df.index], o=df.Open.round(2).tolist(), h=df.High.round(2).tolist(),
                    l=df.Low.round(2).tolist(), c=df.Close.round(2).tolist(), v=df.Volume.astype(int).tolist(),
                    sma50=[None if pd.isna(x) else round(x, 2) for x in df.sma50])

    def pack(r, chart=True):
        p = {k: r[k] for k in ["symbol", "name", "pattern", "status", "close", "R", "entry", "stop", "target", "rr",
                               "risk_pct", "dist", "score", "notes", "rs", "value_cr", "vol_ratio", "above200", "also", "lines", "start"]}
        for k in ["close", "R", "entry", "stop", "target"]:
            p[k] = round(float(p[k]), 2)
        for k in ["rr", "risk_pct", "dist", "value_cr", "vol_ratio"]:
            p[k] = None if p[k] is None or pd.isna(p[k]) else round(float(p[k]), 3)
        if chart:
            p["chart"] = chart_data(r["symbol"])
            try:
                p.update(LV.get(r["symbol"]) or extremes(r["symbol"], data[r["symbol"]]))
            except Exception as e:
                print("extremes failed", r["symbol"], e)
            p["group"] = r.get("group", "")
        return p

    out = dict(asof=str(asof.date()), generated=dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
               universe=len(uni), scanned=len(data), setups=len(S), regime=regime,
               picks=[pack(r) for _, r in picks.iterrows()],
               watchlist=[pack(r, chart=False) for _, r in watch.iterrows()])

    hist_path = os.path.join(a.out, "history.json")
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    hist = update_history(hist, data)
    have = {(p["date"], p["symbol"]) for p in hist}
    for p in out["picks"]:
        if (out["asof"], p["symbol"]) not in have:
            hist.append(dict(date=out["asof"], symbol=p["symbol"], name=p["name"], pattern=p["pattern"],
                             entry=p["entry"], stop=p["stop"], target=p["target"], score=p["score"], result="waiting"))
    out["track_record"] = stats(hist)
    json.dump(hist, open(hist_path, "w"), indent=0)
    json.dump(out, open(latest_path, "w"))
    json.dump({k: v for k, v in out.items() if k != "watchlist"}, open(os.path.join(a.out, "picks", out["asof"] + ".json"), "w"))
    print("picks:", [p["symbol"] for p in out["picks"]])


if __name__ == "__main__":
    main()
