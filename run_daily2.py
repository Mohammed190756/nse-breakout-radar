"""
Daily breakout scan for the Indian equity market (every NSE stock + every stock listed only on BSE).

Run after the market closes (GitHub Actions does this on weekdays at ~18:15 IST):
    python run_daily.py --out . --top 20

Uses each stock's full price history since listing (for all-time high/low and the lifetime chart).
Writes latest.json (picks + watchlist), history.json (every past pick and its outcome),
picks/YYYY-MM-DD.json (archive) and all_setups.csv (every setup found today).
"""
from __future__ import annotations
import argparse, io, json, os, sys, time, datetime as dt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine2 as E
import tf2 as TF

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
HERE = os.path.dirname(os.path.abspath(__file__))
UNIVERSE_FILE = os.path.join(HERE, "universe.csv")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
SME_GROUPS = {"M", "MT", "MS", "ST", "SM", "Z", "ZP"}      # BSE SME platform and suspended/non-compliant groups
KEEP_BARS = 800                                             # recent daily bars kept for scanning


# ------------------------------------------------------------------ universe
def _nse_list():
    import requests
    r = requests.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", headers=UA, timeout=30)
    r.raise_for_status()
    u = pd.read_csv(io.StringIO(r.text))
    u.columns = [c.strip() for c in u.columns]
    u = u[u["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
    return pd.DataFrame(dict(symbol=u["SYMBOL"].str.strip(), name=u["NAME OF COMPANY"].str.strip(),
                             isin=u["ISIN NUMBER"].str.strip(), exch="NSE", yahoo=u["SYMBOL"].str.strip() + ".NS"))


def _bse_list():
    """All BSE main-board equities from BSE's official daily bhavcopy file."""
    import requests
    today = dt.datetime.now(IST).date()
    for back in range(0, 10):
        d = today - dt.timedelta(days=back)
        url = f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{d:%Y%m%d}_F_0000.CSV"
        try:
            r = requests.get(url, headers={**UA, "Referer": "https://www.bseindia.com/"}, timeout=30)
            if r.status_code != 200 or len(r.content) < 20000:
                continue
            b = pd.read_csv(io.StringIO(r.text))
            b.columns = [c.strip() for c in b.columns]
            if "FinInstrmTp" in b:
                b = b[b.FinInstrmTp.astype(str).str.strip().eq("STK")]
            b = b[~b.SctySrs.astype(str).str.strip().isin(SME_GROUPS)]
            b = b[b.ISIN.astype(str).str.strip().str.match(r"^INE[0-9A-Z]{4}01")]    # equity shares only (no bonds/SGBs)
            print("BSE bhavcopy", d, len(b), "equities")
            return pd.DataFrame(dict(symbol=b.TckrSymb.astype(str).str.strip(), name=b.FinInstrmNm.astype(str).str.strip(),
                                     isin=b.ISIN.astype(str).str.strip(), exch="BSE",
                                     yahoo=b.FinInstrmId.astype(str).str.strip() + ".BO",
                                     alt=b.TckrSymb.astype(str).str.strip() + ".BO"))
        except Exception as e:
            print("BSE list", d, e)
    return None


def load_universe() -> pd.DataFrame:
    """Every NSE equity plus every BSE equity that is not also on NSE (matched by ISIN)."""
    saved = pd.read_csv(UNIVERSE_FILE) if os.path.exists(UNIVERSE_FILE) else pd.DataFrame(columns=["symbol", "name"])
    if "exch" not in saved:
        saved["exch"], saved["yahoo"], saved["isin"] = "NSE", saved["symbol"] + ".NS", ""
    try:
        nse = _nse_list()
        if len(nse) < 1500:
            raise ValueError("short NSE list")
    except Exception as e:
        print("NSE list download failed, using saved list:", e)
        nse = saved[saved.exch == "NSE"]
    try:
        bse = _bse_list()
    except Exception as e:
        print("BSE list failed:", e); bse = None
    if bse is None or len(bse) < 1000:
        print("BSE list unavailable, using saved list")
        bse = saved[saved.exch == "BSE"]
    bse = bse[bse["isin"].astype(str).str.match(r"^INE[0-9A-Z]{4}01")]
    nse_isin = set(nse["isin"].dropna().astype(str)) - {"", "nan"}
    bse = bse[~bse["isin"].astype(str).isin(nse_isin)].drop_duplicates("isin")
    taken = set(nse.symbol)
    bse = bse.assign(symbol=[s if s not in taken else s + "-BSE" for s in bse.symbol])
    u = pd.concat([nse, bse], ignore_index=True).drop_duplicates("symbol")
    if len(u) > 1500:
        u.to_csv(UNIVERSE_FILE, index=False)
    print(f"universe: {(u.exch == 'NSE').sum()} NSE + {(u.exch == 'BSE').sum()} BSE-only = {len(u)}")
    return u


# ------------------------------------------------------------------ prices (full lifetime)
def clean(x: pd.DataFrame) -> pd.DataFrame:
    """Drop obvious bad ticks (highs/lows far away from nearby closes)."""
    med = x.Close.rolling(11, center=True, min_periods=1).median()
    return x[(x.High <= med * 1.5) & (x.Low >= med * 0.5)]


def fix_history(x: pd.DataFrame) -> pd.DataFrame:
    """Indian stocks move at most ~20% a day (circuit limits), so a bigger one-day jump is a data problem:
    an unadjusted split/bonus (adjust the older prices) or broken early data (drop everything before it)."""
    for _ in range(20):
        c = x.Close.values
        if len(c) < 2:
            return x
        r = c[1:] / c[:-1]
        bad = np.where((r > 1.6) | (r < 0.55))[0]
        if not len(bad):
            return x
        i = bad[-1]                                   # newest jump first
        ratio = r[i]
        f = next((f for f in (1.5, 2, 2.5, 3, 4, 5, 10, 20) if abs(1 / ratio / f - 1) < 0.08), None)
        if f:                                         # e.g. 1:1 bonus -> old prices are 2x too high
            old = x.index[:i + 1]
            x = x.copy()
            x.loc[old, ["Open", "High", "Low", "Close"]] /= f
            x.loc[old, "Volume"] *= f
        else:
            x = x.iloc[i + 1:]
    return x


def _fetch(pairs, chunk=60, pause=2.0, failed=None):
    """Yields (symbol, cleaned full history) for (symbol, yahoo ticker) pairs; waits and retries when Yahoo throttles."""
    import yfinance as yf
    for i in range(0, len(pairs), chunk):
        part = pairs[i:i + chunk]
        tick = [y for _, y in part]
        data = None
        for attempt in range(5):
            try:
                data = yf.download(tick, period="max", interval="1d", group_by="ticker", auto_adjust=False,
                                   threads=True, progress=False)
            except Exception as e:
                print("download error", i, e); data = None
            errs = " ".join(str(v) for v in getattr(getattr(yf, "shared", None), "_ERRORS", {}).values())
            if "Rate" not in errs and data is not None:
                break
            wait = 60 * (attempt + 1)
            print(f"Yahoo is throttling requests — waiting {wait}s and retrying chunk {i}", flush=True)
            time.sleep(wait)
        n_ok = 0
        for sym, y in part:
            df = None
            try:
                if data is not None and not data.empty:
                    df = data[y] if isinstance(data.columns, pd.MultiIndex) else data
                    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                    df = df[(df.Close > 0) & (df.Low > 0)]
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    df = fix_history(clean(df)) if len(df) >= 120 else None
            except Exception:
                df = None
            if df is None or len(df) < 120:
                if failed is not None:
                    failed.append(sym)
                continue
            n_ok += 1
            yield sym, df
        print(f"downloaded {min(i + chunk, len(pairs))}/{len(pairs)}  ok in chunk={n_ok}", flush=True)
        time.sleep(pause)


def refetch_full(pairs, asof):
    """Yahoo's period="max" history sometimes leaves out the latest session for many stocks, while its short-range
    data (period="5d") has it. Fetch the last few daily bars that way. Returns {symbol: DataFrame of recent bars}."""
    import yfinance as yf
    out = {}
    for i in range(0, len(pairs), 100):
        part = pairs[i:i + 100]
        data = None
        for attempt in range(3):
            try:
                data = yf.download([y for _, y in part], period="5d", interval="1d", group_by="ticker",
                                   auto_adjust=False, threads=True, progress=False)
                break
            except Exception as e:
                print("recent-bars error", i, e, flush=True); time.sleep(20 * (attempt + 1))
        for sym, y in part:
            try:
                df = data[y] if isinstance(data.columns, pd.MultiIndex) else data
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df = df[(df.Close > 0) & (df.Low > 0)]
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                if len(df) and df.index[-1] >= asof:
                    out[sym] = df
            except Exception:
                pass
        print(f"recent bars {min(i + 100, len(pairs))}/{len(pairs)}  fresh={len(out)}", flush=True)
        time.sleep(1.0)
    return out


def patch_recent(k, rows, data, LV, LIFE, MON):
    """Adds the missing recent daily bars to a stock's history and updates its levels and weekly/monthly series."""
    d = data[k]
    rows = rows[rows.index > d.index[-1]]
    if not len(rows):
        return
    d = pd.concat([d, rows[d.columns]]).iloc[-KEEP_BARS:]
    data[k] = d
    lv = dict(LV.get(k) or {})
    hi_i, lo_i = rows.High.idxmax(), rows.Low.idxmin()
    if rows.High.max() > lv.get("ath", 0):
        lv["ath"], lv["ath_date"] = round(float(rows.High.max()), 2), str(hi_i.date())
    if rows.Low.min() < lv.get("atl", 1e18):
        lv["atl"], lv["atl_date"] = round(float(rows.Low.min()), 2), str(lo_i.date())
    y = d.iloc[-252:]
    lv["hi52"], lv["lo52"] = round(float(y.High.max()), 2), round(float(y.Low.min()), 2)
    LV[k] = lv
    w = weekly(d)
    if len(w) > 2 and k in LIFE:
        LIFE[k] = pd.concat([LIFE[k][LIFE[k].index < w.index[1]], w.iloc[1:]])
    m = TF.resample(d, "ME")
    if len(m) > 2 and k in MON:
        MON[k] = pd.concat([MON[k][MON[k].index < m.index[1]], m.iloc[1:]])


def download_full(uni: pd.DataFrame):
    """Yields (symbol, full daily history since listing) for every stock in the universe.
    BSE stocks Yahoo does not know by their BSE code are tried again by their BSE symbol."""
    failed = []
    yield from _fetch(list(uni[["symbol", "yahoo"]].itertuples(index=False, name=None)), failed=failed)
    if "alt" in uni:
        alt = uni[uni.symbol.isin(set(failed)) & uni["alt"].notna()]
        alt = [(s, a) for s, a in alt[["symbol", "alt"]].itertuples(index=False, name=None) if isinstance(a, str) and a.endswith(".BO")]
        if alt:
            print(f"retrying {len(alt)} BSE stocks by symbol", flush=True)
            yield from _fetch(alt)


def levels(full: pd.DataFrame) -> dict:
    y = full.iloc[-252:]
    return dict(ath=round(float(full.High.max()), 2), ath_date=str(full.High.idxmax().date()),
                atl=round(float(full.Low.min()), 2), atl_date=str(full.Low.idxmin().date()),
                hi52=round(float(y.High.max()), 2), lo52=round(float(y.Low.min()), 2), since=str(full.index[0].date()))


def weekly(full: pd.DataFrame) -> pd.DataFrame:
    w = full.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    return w.dropna()


def sig(x, n=4):
    """Round to n significant figures (keeps the JSON small)."""
    return float(f"{x:.{n}g}")


def load_backtest(out_dir):
    for p in (os.path.join(out_dir, "backtest.json"), os.path.join(HERE, "backtest.json")):
        if os.path.exists(p):
            try:
                return json.load(open(p))
            except Exception:
                pass
    return None


def bt_for(bt, score, pattern, group):
    """Historical results for setups like this one (same score band / pattern / group)."""
    if not bt:
        return None
    band = next((b for b in bt.get("by_score", []) if b["lo"] <= score < b["hi"]), None)
    return dict(band=band, pattern=bt.get("by_pattern", {}).get(pattern), group=bt.get("by_group", {}).get(group))


# ------------------------------------------------------------------ Shariah screen and themes
import re
SECTOR_FILE = os.path.join(HERE, "sectors.json")
THEME_FILE = os.path.join(HERE, "themes.json")
# businesses not permitted: conventional finance & insurance, alcohol, tobacco, gambling, hotels/casinos,
# entertainment, broadcasting and advertising
HARAM_IND = re.compile(r"bank|insurance|credit services|capital markets|asset management|mortgage|financial|"
                       r"brewer|distiller|winer|tobacco|gambling|casino|entertainment|broadcasting", re.I)
# excluded: banks, NBFCs and other finance; alcohol; tobacco; gambling; entertainment (films, TV, music)
DEBT_MAX, CASH_MAX = 0.50, 0.50                 # excluded only if debt (or cash) is more than 50% of market value


YH = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36", "Accept": "application/json"}
TS_TYPES = ["annualTotalDebt", "quarterlyTotalDebt", "annualCashCashEquivalentsAndShortTermInvestments",
            "quarterlyCashCashEquivalentsAndShortTermInvestments", "annualOrdinarySharesNumber",
            "quarterlyOrdinarySharesNumber", "annualShareIssued", "quarterlyShareIssued"]


def _yahoo_profile(sess, ysym):
    """Sector and industry from Yahoo's public search service (works where the .info service is blocked)."""
    r = sess.get("https://query2.finance.yahoo.com/v1/finance/search",
                 params=dict(q=ysym, quotesCount=5, newsCount=0, listsCount=0), headers=YH, timeout=20)
    r.raise_for_status()
    for q in r.json().get("quotes", []):
        if (q.get("symbol") or "").upper() == ysym.upper():
            return q.get("sectorDisp") or q.get("sector") or "", q.get("industryDisp") or q.get("industry") or ""
    return "", ""


def _yahoo_balance(sess, ysym):
    """Latest total debt, cash & short-term investments and share count from Yahoo's statements service."""
    now = int(time.time())
    r = sess.get(f"https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/{ysym}",
                 params=dict(type=",".join(TS_TYPES), period1=now - 4 * 365 * 86400, period2=now + 86400),
                 headers=YH, timeout=20)
    r.raise_for_status()
    best = {}
    for res in (r.json().get("timeseries") or {}).get("result") or []:
        t = (res.get("meta") or {}).get("type", [""])[0]
        key = "debt" if "TotalDebt" in t else "cash" if "Cash" in t else "shares"
        for v in res.get(t) or []:
            if not v or not v.get("reportedValue"):
                continue
            d = v.get("asOfDate", "")
            if key not in best or d > best[key][0]:
                best[key] = (d, float(v["reportedValue"]["raw"]))
    return {k: v[1] for k, v in best.items()}, max((v[0] for v in best.values()), default="")


def fundamentals(symbols, yahoo, prices=None, max_age_days=30):
    """Sector, industry, debt, cash and share count from Yahoo Finance; cached in sectors.json, refreshed monthly.
    Market value = latest close x shares, worked out fresh each day."""
    import requests
    cache = {}
    if os.path.exists(SECTOR_FILE):
        try:
            cache = json.load(open(SECTOR_FILE))
        except Exception:
            cache = {}
    today = dt.date.today()
    def stale(s):
        c = cache.get(s)
        return not c or "shares" not in c or (today - dt.date.fromisoformat(c.get("asof", "2000-01-01"))).days > max_age_days
    todo = [s for s in symbols if stale(s)]
    if todo:
        sess = requests.Session()
        fails = done = 0
        for s in todo:
            ysym = yahoo.get(s) or s + ".NS"
            try:
                sec, ind = _yahoo_profile(sess, ysym)
                bal, bdate = _yahoo_balance(sess, ysym)
                if not bal.get("shares") or not (sec or ind):
                    raise ValueError("incomplete data")
                cache[s] = dict(sector=sec, industry=ind, shares=bal["shares"], debt=bal.get("debt", 0.0),
                                cash=bal.get("cash", 0.0), balance_date=bdate, asof=str(today))
                fails = 0; done += 1
            except Exception as e:
                msg = str(e)
                if "incomplete" not in msg:
                    fails += 1
                if "429" in msg or "Too Many" in msg:
                    time.sleep(30)
                if fails >= 25:
                    print("fundamental lookups paused (Yahoo refused):", msg[:200]); break
            time.sleep(0.25)
        json.dump(cache, open(SECTOR_FILE, "w"), indent=0)
        print(f"fundamental lookups: {done} of {len(todo)} done, cache {len(cache)}")
    out = {}
    for s in symbols:
        c = dict(cache.get(s) or {})
        if c.get("shares") and prices and prices.get(s):
            c["mcap"] = c["shares"] * float(prices[s])
        out[s] = c
    return out


def shariah(f):
    """(passes, reason). A stock whose data cannot be verified does not pass."""
    if not f or not f.get("mcap"):
        return False, "data not available to verify"
    if (f.get("sector") or "").lower() == "financial services" or HARAM_IND.search(f.get("industry") or ""):
        return False, f"business not permitted ({f.get('industry') or f.get('sector')})"
    m = float(f["mcap"]); d = float(f.get("debt") or 0); c = float(f.get("cash") or 0)
    if d / m > DEBT_MAX:
        return False, f"debt is {d / m:.0%} of market value (limit 50%)"
    if c / m > CASH_MAX:
        return False, f"cash is {c / m:.0%} of market value (limit 50%)"
    return True, f"business permitted; debt {d / m:.0%} and cash {c / m:.0%} of market value (limits 50%)"


def load_themes():
    try:
        return json.load(open(THEME_FILE))
    except Exception:
        return {}


def theme_of(sym, name, industry, T):
    """All themes a stock belongs to (curated list, company name or industry)."""
    out = []
    for th, r in T.items():
        if (sym in r.get("symbols", []) or (r.get("name") and re.search(r["name"], name or "", re.I))
                or (r.get("industry") and industry and re.search(r["industry"], industry, re.I))):
            out.append(th)
    return out


# Client's priority themes (21 Dec 2026). Ranking stays by score; in close calls these go first:
# a themed stock moves ahead of others scoring up to 5 points higher (EV 4.5, power 4).
PRIORITY_THEMES = {"Semiconductors & electronics": (1, 5.0, "Semiconductors"),
                   "EV ecosystem": (2, 4.5, "EV ecosystem & charging"),
                   "Power & power infrastructure": (3, 4.0, "Power & power infrastructure"),
                   "Green energy": (3, 4.0, "Power & power infrastructure (green energy)")}


def priority_theme(sym, name, industry, T):
    """The client's highest-priority theme a stock belongs to ('' if none)."""
    ths = [t for t in theme_of(sym, name, industry, T) if t in PRIORITY_THEMES]
    return min(ths, key=lambda t: PRIORITY_THEMES[t][0]) if ths else ""


def prio_bonus(t):
    return PRIORITY_THEMES[t][1] if t in PRIORITY_THEMES else 0.0


def theme_strength(T, data, names, F):
    """Each theme's median 3- and 6-month return across its members: today's ranking of the themes."""
    rows = []
    for th in T:
        r3, r6, n = [], [], 0
        for s, df in data.items():
            if th in theme_of(s, names.get(s, ""), (F.get(s) or {}).get("industry", ""), {th: T[th]}):
                c = df.Close
                if len(c) > 130:
                    r3.append(c.iloc[-1] / c.iloc[-64] - 1); r6.append(c.iloc[-1] / c.iloc[-127] - 1); n += 1
        if n >= 3:
            rows.append(dict(theme=th, members=n, r3=round(float(np.median(r3)) * 100, 1),
                             r6=round(float(np.median(r6)) * 100, 1)))
    rows.sort(key=lambda x: -(0.5 * x["r3"] + 0.5 * x["r6"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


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
        if res == "open" and len(fut) - trig > p.get("hold", 30):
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
G_ATH, G_H52, G_ATL, G_L52, G_MID = ("20–30% below all-time high", "20–30% below 52-week high",
                                     "20–30% above all-time low", "20–30% above 52-week low", "Middle range")
BANDS = [("atl", G_ATL), ("lo52", G_L52), ("ath", G_ATH), ("hi52", G_H52)]   # scarcest groups first


def band_of(close, lv):
    """The 20–30% group a stock falls in (first match in BANDS order), or the middle range."""
    for key, label in BANDS:
        v = lv.get(key)
        if not v:
            continue
        x = close / v - 1 if key in ("atl", "lo52") else 1 - close / v
        if 0.20 <= x <= 0.30:
            return label
    return G_MID



def _complete(prev):
    """True if the saved run was made after that day's close (not a half-day run during market hours)."""
    try:
        gen = dt.datetime.strptime(prev["generated"][:16], "%Y-%m-%d %H:%M")
        asof = dt.date.fromisoformat(prev["asof"])
    except Exception:
        return False
    return gen.date() > asof or gen.time() >= dt.time(15, 45)


def session_ok(latest_path, force):
    """Run only after the close, and only once per trading day (the schedule tries several times each evening)."""
    now = dt.datetime.now(IST)
    if now.weekday() < 5 and dt.time(9, 0) <= now.time() < dt.time(15, 45):
        print("Market is open - waiting for the close so that no half-day prices are used.")
        return False
    if force or not os.path.exists(latest_path):
        return True
    try:
        prev = json.load(open(latest_path))
    except Exception:
        return True
    d = now.date() if (now.weekday() < 5 and now.time() >= dt.time(15, 45)) else now.date() - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    if _complete(prev) and prev.get("asof", "") >= str(d):
        print("Already updated with the", prev["asof"], "close - nothing to do.")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-value-cr", type=float, default=5.0, help="min 20-day avg traded value for picks (Rs crore)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="scan only first N symbols (testing)")
    ap.add_argument("--models", default="A,B,C,E", help="which models to publish, each to its own folder")
    a = ap.parse_args()
    MODELS = [m_ for m_ in a.models.split(",") if m_]
    now_ = dt.datetime.now(IST)
    intraday = now_.weekday() < 5 and dt.time(9, 0) <= now_.time() < dt.time(15, 45)
    cutoff = pd.Timestamp(now_.date()) if (intraday and a.force) else None   # manual run in market hours: use
    if cutoff is not None:                                                    # only bars before today (last close)
        print("Market is open - manual run uses prices up to the previous close only", flush=True)
    elif not session_ok(os.path.join(a.out, "model-a", "latest.json"), a.force):
        build_common(a.out)                          # the main scan may have finished since: refresh the agreement page
        return

    uni = load_universe()
    if a.limit:
        uni = uni.head(a.limit)
    info = uni.set_index("symbol")[["name", "exch", "yahoo"]].to_dict("index")
    data, LV, LIFE, MON = {}, {}, {}, {}
    for sym, full in download_full(uni):
        if cutoff is not None:
            full = full[full.index < cutoff]
            if len(full) < 120:
                continue
        data[sym] = full.iloc[-KEEP_BARS:]
        LV[sym] = levels(full)
        LIFE[sym] = weekly(full)
        MON[sym] = TF.resample(full, "ME")
    if not data:
        sys.exit("no data downloaded")
    asof = max(df.index[-1] for df in data.values())
    data = {k: v for k, v in data.items() if v.index[-1] >= asof - pd.Timedelta(days=5)}
    stale = [k for k, v in data.items() if v.index[-1] < asof]
    if stale:                                            # Yahoo left out the latest session for these: fetch them again
        print(f"{len(stale)} of {len(data)} stocks lack the {asof.date()} prices - downloading them again", flush=True)
        ymap = dict(zip(uni.symbol, uni.yahoo))
        got = refetch_full([(k, ymap[k]) for k in stale if isinstance(ymap.get(k), str)], asof)
        for k, rows in got.items():
            if cutoff is not None:
                rows = rows[rows.index < cutoff]
            try:
                patch_recent(k, rows, data, LV, LIFE, MON)
            except Exception as e:
                print("patch failed", k, e)
        n_all = len(data)
        data = {k: v for k, v in data.items() if v.index[-1] >= asof}   # never publish yesterday's price as today's
        print(f"fixed {len(got)}; stocks with {asof.date()} prices: {len(data)} of {n_all}", flush=True)
        if len(data) < 0.7 * n_all:
            sys.exit(f"Only {len(data)} of {n_all} stocks have {asof.date()} prices - not publishing stale pages")
    print("stocks with current prices:", len(data))

    latest_path = os.path.join(a.out, "model-a", "latest.json")
    if os.path.exists(latest_path) and not a.force:
        prev = json.load(open(latest_path))
        if prev.get("asof") == str(asof.date()) and _complete(prev):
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

    # relative strength (6-month return percentile across the whole market)
    r6 = {s: df.Close.iloc[-1] / df.Close.iloc[-min(126, len(df) - 1)] - 1 for s, df in data.items()}
    rs = pd.Series(r6).rank(pct=True) * 100

    # every stock is scanned on three timeframes: monthly (long-term), weekly (medium-term), daily (short-term)
    setups = []
    for s, df in data.items():
        liq = float((df.Close * df.Volume).iloc[-20:].mean() / 1e7)
        if not liq > 0:                               # no trades at all (suspended) - nothing to buy
            continue
        rsv = float(rs.get(s, 50))
        found = []
        try:
            r = E.scan_stock(df, rs_pct=rsv, min_value_cr=0.0, min_price=0.0)
            if r:
                r["tf"] = "D"; found.append(r)
        except Exception:
            pass
        try:
            m = MON[s]
            cands = [x for x in (TF.ath_breakout(m, rsv), TF.scan_tf(m, rsv, "M") if len(m) >= 36 else None) if x]
            if cands:
                found.append(max(cands, key=lambda x: x["score"]))
        except Exception as e:
            print("monthly scan failed", s, e)
        try:
            if len(LIFE[s]) >= 60:
                r = TF.scan_tf(LIFE[s], rsv, "W")
                if r:
                    found.append(r)
        except Exception as e:
            print("weekly scan failed", s, e)
        for r in found:
            r["symbol"] = s; r["name"] = info.get(s, {}).get("name", s); r["exch"] = info.get(s, {}).get("exch", "NSE")
            r["rs"] = round(rsv, 0); r["value_cr"] = liq; r["price"] = float(df.Close.iloc[-1])
            r["zone"] = band_of(float(df.Close.iloc[-1]), LV[s])
            setups.append(r)
    print("setups found:", len(setups))
    if not setups:
        sys.exit("no setups")
    S = pd.DataFrame(setups).sort_values("score", ascending=False)
    print("setups by timeframe:", S.tf.value_counts().to_dict())
    # ---- Shariah screen: only compliant stocks are ever recommended
    LIVE = ["Near breakout", "Breakout today", "Breakout this week", "Breakout this month"]
    S = S[S.status.isin(LIVE)]                        # only possible picks need company data
    F = fundamentals(list(S.symbol.unique()), {k: v.get("yahoo") for k, v in info.items()},
                     prices=S.groupby("symbol").price.last().to_dict())
    S["sector"] = S.symbol.map(lambda x: (F.get(x) or {}).get("sector", ""))
    S["industry"] = S.symbol.map(lambda x: (F.get(x) or {}).get("industry", ""))
    sh = {x: shariah(F.get(x)) for x in S.symbol.unique()}
    S["shariah"] = S.symbol.map(lambda x: sh[x][1])
    bad = sorted(x for x, v in sh.items() if not v[0])
    print(f"Shariah screen: {len(sh) - len(bad)} of {len(sh)} stocks pass; excluded e.g.", bad[:30])
    if not any(f.get("mcap") for f in F.values()):
        sys.exit("No company data could be verified today (Yahoo unavailable) - keeping yesterday's page unchanged.")
    S = S[S.symbol.map(lambda x: sh[x][0])]
    # ---- themes, ranked by their current strength
    T = load_themes()
    names = {k: v.get("name", "") for k, v in info.items()}
    TS = theme_strength(T, data, names, F)
    rank = {r["theme"]: r["rank"] for r in TS}
    print("theme ranking:", [(r["theme"], r["r3"], r["r6"]) for r in TS])
    def best_theme(r):
        ths = sorted(theme_of(r.symbol, r["name"], r.industry, T), key=lambda t: rank.get(t, 99))
        return ths[0] if ths else ""
    S["theme"] = [best_theme(r) for _, r in S.iterrows()]          # shown on the card for information only
    S["theme_rank"] = S.theme.map(lambda t: rank.get(t, 99) if t else 99)
    S["ptheme"] = [priority_theme(r.symbol, r["name"], r.industry, T) for _, r in S.iterrows()]   # client's priority themes
    print("priority-theme setups:", S.ptheme.value_counts().to_dict())
    # ---- chart reading for every live setup: pressure building, buy zone, where the setup fails, market leader
    CAND = {"D": data, "W": LIFE, "M": MON}
    ex = [chart_extras(r, CAND[r.tf][r.symbol], data[r.symbol], float(rs.get(r.symbol, 50))) for _, r in S.iterrows()]
    S = pd.concat([S.reset_index(drop=True), pd.DataFrame(ex)], axis=1)
    # ---- the three models score every live setup
    C2 = model_c2_setups(data, LV, LIFE, rs, info, S, T, rank, uni) if "C" in MODELS else None   # Model C: breakout study
    S["scoreC"] = np.nan
    E5 = model_e_setups(data, LV, LIFE, rs, info, S, T, rank) if "E" in MODELS else None   # Model E: all-time high
    S["scoreA"] = (0.9 * S.score + 10 * S.pressure).round(1)          # Model A: 8 chart factors 90% + pressure building 10%
    pat = S.parts.map(lambda p: p.get("pattern", 0) / E.W_PATTERN if isinstance(p, dict) else np.nan)
    tst = S.parts.map(lambda p: p.get("tests", 0) / E.W_TESTS if isinstance(p, dict) else np.nan)
    S["scoreB"] = (100 * (0.6 * pat + 0.2 * tst + 0.2 * S.pressure)).round(1)   # Model B: the chart alone
    print("model scores ready:", {k: int(S[k].notna().sum()) for k in ("scoreA", "scoreB", "scoreC")})
    for MODEL in MODELS:
        if MODEL == "C":
            if C2 is None or not len(C2):
                print("Model C: no new scores today - page left unchanged"); continue
            publish(MODEL, C2.copy(), a, uni, data, LV, LIFE, MON, asof, regime, TS, info)
        elif MODEL == "E":
            if E5 is None or not len(E5):
                print("Model E: nothing to publish today"); continue
            publish(MODEL, E5.copy(), a, uni, data, LV, LIFE, MON, asof, regime, TS, info)
        else:
            publish(MODEL, S.copy(), a, uni, data, LV, LIFE, MON, asof, regime, TS, info)
    build_common(a.out)





MODEL_NAMES = {"A": "Model A: 8 chart factors 90% (pattern, resistance tests, base, volume, tightness, room to run, closeness, reward:risk) + pressure building 10%",
               "B": "Model B: the chart alone — pattern quality 60%, resistance tests 20%, pressure building 20%",
               "E": "Model E: all-time high — stocks 0–20% below their lifetime high (set at least 3 months ago), closest first; 20 picks, any size",
               "ALL": "All models agree: stocks picked by several of the lists — current app and Models A, B, C and E (most lists first)",
               "C": "Model C: learned from every breakout on NSE/BSE since 2000 — stocks 0–10% below their ceiling, ranked by the chance of a close above it within 5 sessions (10-session chance shown for information); 6 large, 6 mid and 8 small caps"}
C_CONF = {"High": 60.0, "Medium": 45.0}      # replaced by the levels saved with the model
C2M = {}                                      # Model C's learned models, reused by Model E
# Market-cap groups (AMFI list effective 1 Aug 2026, Jan-Jun 2026 averages): rank 100 = Rs 1.06 lakh Cr, rank 250 = Rs 33,664 Cr.
# Update these two numbers after each AMFI rejig (next: list effective 1 Feb 2027).
CAP_LARGE, CAP_MID = 106000.0, 33664.0       # Rs crore
CAP_SLOTS = {"Large cap": 6, "Mid cap": 6, "Small cap": 8}
MC_URL = "https://raw.githubusercontent.com/Mohammed190756/nse-breakout-radar/modelc/"
TOP_N = 10
ZONE = {"D": 0.02, "W": 0.03, "M": 0.05}          # buy zone: this far below the breakout level (but not below the base)
HIGH_PATTERNS = ("All-time high breakout", "Multi-year high breakout", "Multi-year high", "52-week high")


def chart_extras(r, cand, daily, rsv):
    """Reads the chart of the setup's own timeframe: pressure building into the level, the buy zone,
    the level where the setup fails (bottom of the base) and whether the stock is a market leader."""
    out = dict(pressure=0.0, p_hl=0.0, p_dry=0.0, p_narrow=0.0, signs=[], base_low=float(r.stop), bz_lo=float(r.R),
               in_zone=False, leader=False)
    try:
        d = E.prepare(cand.iloc[-400:])
        n = len(d)
        b0 = int(d.index.searchsorted(pd.Timestamp(r.start))) if r.get("start") else n - 20
        b0 = min(max(0, b0), n - 7)
        base = d.iloc[b0:n - 1]
        last = d.iloc[-1]
        k = max(2, len(base) // 3)
        l1, l3 = float(base.Low.iloc[:k].min()), float(base.Low.iloc[-k:].min())
        hl = float(np.clip((l3 / l1 - 1) / 0.08, 0, 1)) if l1 > 0 else 0.0
        ratio = float(last.vol10 / last.vol50) if last.vol50 > 0 else np.nan
        dry = float(np.clip((1.1 - ratio) / 0.5, 0, 1)) if np.isfinite(ratio) else 0.0
        rng = (d.High.rolling(10).max() - d.Low.rolling(10).min()) / d.Close
        r10 = float(rng.iloc[-1]); typ = float(rng.iloc[-110:-10].median()) if n > 40 else np.nan
        nr = r10 / typ if np.isfinite(typ) and typ > 0 else np.nan
        narrow = float(np.clip(1.5 - nr, 0, 1)) if np.isfinite(nr) else 0.0
        u = {"D": "days", "W": "weeks", "M": "months"}[r.tf]
        signs = []
        if l3 > l1 * 1.01:
            signs.append(f"Rising lows: the recent low is {(l3 / l1 - 1) * 100:.0f}% above the early low of the base")
        if np.isfinite(ratio) and ratio < 0.85:
            signs.append(f"Volume drying up: last 10 {u} at {ratio * 100:.0f}% of normal")
        if np.isfinite(nr) and nr < 0.8:
            signs.append(f"Price range narrowing: last 10 {u} {nr * 100:.0f}% of the usual range")
        R = float(r.R)
        base_low = float(base.Low.min())
        if not base_low < R * 0.995:
            base_low = float(r.stop)
        bz_lo = max(R * (1 - ZONE[r.tf]), base_low)
        out.update(pressure=round((hl + dry + narrow) / 3, 3), p_hl=round(hl, 2), p_dry=round(dry, 2),
                   p_narrow=round(narrow, 2), signs=signs, base_low=round(base_low, 2), bz_lo=round(bz_lo, 2),
                   in_zone=bool(bz_lo <= float(last.Close) <= R))
    except Exception as e:
        print("chart reading failed", r.symbol, r.tf, e)
    try:                                             # market leader (the Model D idea, kept as a tag)
        q = E.prepare(daily.iloc[-400:]).iloc[-1]
        q20 = E.prepare(daily.iloc[-400:]).sma200.iloc[-21]
        hi52 = float(daily.High.iloc[-252:].max())
        out["leader"] = bool(rsv >= 85 and q.Close > q.sma50 > q.sma200 and q.sma200 > q20 and q.Close >= 0.85 * hi52
                             and q.atr / q.Close <= 0.035 and q.value_cr >= 5)
    except Exception:
        pass
    return out


C_WORDS = {   # Model C measurement -> plain words (value shown after the colon)
    "mkt_vs_sma200": ("Market vs its 200-day average", "pct"), "mkt_vs_sma50": ("Market vs its 50-day average", "pct"),
    "mkt_ret21": ("Market 1-month change", "pct"), "mkt_ret63": ("Market 3-month change", "pct"),
    "mkt_vol21": ("Market volatility", "pct"), "atr_pct": ("Typical daily swing", "pct"),
    "from_hi52": ("Distance from 52-week high", "pct"), "from_lo52": ("Height above 52-week low", "pct"),
    "from_ath": ("Distance from all-time high", "pct"), "from_atl": ("Height above all-time low", "pct"),
    "vs_sma200": ("Price vs 200-day average", "pct"), "vs_sma50": ("Price vs 50-day average", "pct"),
    "vs_sma20": ("Price vs 20-day average", "pct"), "slope_sma200": ("200-day average trend", "pct"),
    "slope_sma50": ("50-day average trend", "pct"), "slope_sma20": ("20-day average trend", "pct"),
    "ret_5": ("1-week change", "pct"), "ret_21": ("1-month change", "pct"), "ret_63": ("3-month change", "pct"),
    "ret_126": ("6-month change", "pct"), "ret_252": ("1-year change", "pct"), "rsi14": ("RSI (14)", "num"),
    "adx14": ("Trend strength (ADX)", "num"), "di_spread": ("Buyers vs sellers (DI spread)", "num"),
    "bbw_pctile": ("Bollinger squeeze (percentile)", "num"), "range10_vs_typ": ("10-day range vs normal", "x"),
    "vol_vs_50": ("Today's volume vs normal", "x"), "vol10_vs_50": ("10-day volume vs normal", "x"),
    "updown_vol50": ("Up-day vs down-day volume", "x"), "close_in_range": ("Close position in the day's range", "pct"),
    "up_days20": ("Up days in the last 20", "num"), "max_dd63": ("Deepest fall in 3 months", "pct"),
    "dist": ("Distance below the ceiling", "pct"), "risk_pct": ("Risk to the stop", "pct"),
    "target_pct": ("Room to the target", "pct"), "rr": ("Reward : risk", "x"), "value_cr": ("Traded per day (₹ Cr)", "num"),
    "log_turnover_cr": ("Trading activity", "num"), "age_years": ("Years listed", "num"), "f_tests": ("Tests of the level", "num"),
    "f_base": ("Base length (bars)", "num"), "f_udr": ("Up/down volume in the base", "x"), "tf": ("Chart", "cat"),
    "pattern": ("Pattern", "cat"), "p_pattern": ("Pattern quality points", "num"), "p_volume": ("Volume points", "num"),
    "p_tightness": ("Tightness points", "num"), "p_room": ("Room-to-run points", "num"), "p_tests": ("Resistance-test points", "num"),
    "p_closeness": ("Closeness points", "num"), "p_base": ("Base-length points", "num"), "p_rr": ("Reward:risk points", "num"),
    "zero_vol_days20": ("Days without trades (last 20)", "num"), "gap_pct": ("Today's opening gap", "pct"),
    "body_pct": ("Today's candle body", "pct"), "obv_slope20": ("On-balance volume trend", "num"),
    "macd_n": ("MACD", "pct"), "macd_hist_n": ("MACD histogram", "pct"), "bbw": ("Bollinger width", "pct"),
    "range10": ("10-day range", "pct"), "price": ("Price (₹)", "num"), "log_price": ("Price level", "num"),
    "level_age": ("Age of the ceiling (sessions)", "num"), "touches": ("Tests of the ceiling", "num"),
    "base_depth": ("Depth of the base", "pct"), "lows_rise": ("Rise of recent lows above the base low", "pct"),
    "last_touch_bars": ("Sessions since the last test", "num"), "closes_near20": ("Closes within 2% of the ceiling (20 days)", "num"),
    "level_is_hi252": ("Ceiling is the 52-week high", "yn"), "next_gap": ("Clear room above the ceiling", "pct"),
    "close_vs_5": ("Change over the last 5 sessions", "pct"), "vol3_vs_50": ("Last 3 days' volume vs normal", "x"),
    "vol_trend": ("Volume picking up (3-day vs 10-day)", "x"), "rsi_max10": ("Highest RSI in 10 days", "num"),
    "macd_cross_up": ("MACD turned up in the last 5 days", "yn"), "d5_rsi14": ("RSI change over 5 days", "num"),
    "d10_rsi14": ("RSI change over 10 days", "num"), "d5_adx14": ("ADX change over 5 days", "num"),
    "d10_adx14": ("ADX change over 10 days", "num"), "d5_di_spread": ("DI spread change over 5 days", "num"),
    "d10_di_spread": ("DI spread change over 10 days", "num"), "d5_bbw_pctile": ("Squeeze change over 5 days", "num"),
    "d10_bbw_pctile": ("Squeeze change over 10 days", "num"), "d5_obv_slope20": ("OBV trend change over 5 days", "num"),
    "d10_obv_slope20": ("OBV trend change over 10 days", "num"), "d5_vs_sma50": ("Gain vs 50-day average over 5 days", "pct"),
    "d10_vs_sma50": ("Gain vs 50-day average over 10 days", "pct"), "d5_range10_vs_typ": ("Range change over 5 days", "x"),
    "d10_range10_vs_typ": ("Range change over 10 days", "x"), "d5_macd_hist_n": ("MACD histogram change over 5 days", "pct"),
    "d3_macd_hist_n": ("MACD histogram change over 3 days", "pct")}


def _c_text(f, v):
    lab, kind = C_WORDS.get(f, (f.replace("_", " "), "num"))
    try:
        if kind == "cat":
            return f"{lab}: " + str({"M": "monthly", "W": "weekly", "D": "daily"}.get(str(v), v))
        v = float(v)
        if not np.isfinite(v):
            return lab
        if kind == "yn":
            return f"{lab}: " + ("yes" if v >= 0.5 else "no")
        return f"{lab}: " + ({"pct": f"{v * 100:+.1f}%", "x": f"{v:.2f}×"}.get(kind) or (f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}"))
    except Exception:
        return lab


def model_c2_setups(data, LV, LIFE, rs, info, S, T, rank, uni):
    """New Model C. For every stock sitting 0-8% under an untaken ceiling, the learned chance that it closes
    0.5%+ above that ceiling within 3 sessions (bstudy.py). Returns setup rows ready for publish()."""
    global C_CONF
    try:
        import requests, lightgbm as lgb
        import backtest2 as B2, bstudy as BS
        meta = requests.get(MC_URL + "metaC2.json", timeout=60).json()
        model = lgb.Booster(model_str=requests.get(MC_URL + "modelC2.txt", timeout=120).text)        # 5 sessions
        try:
            model10 = lgb.Booster(model_str=requests.get(MC_URL + "modelC2_10.txt", timeout=120).text)  # 10 sessions
        except Exception:
            model10 = None
        C_CONF = meta.get("confidence", C_CONF)
    except Exception as e:
        print("new Model C not available yet:", e)
        return None
    MK = B2.market()
    C2M.update(meta=meta, model=model, model10=model10, MK=MK)
    keep, feats = [], []
    for s_, df in data.items():
        if len(df) < 300:
            continue
        try:
            lv = BS.live_level(df)
            if lv is None:
                continue
            Fd = B2.features(df)
            Fd = Fd.join(BS.change_features(Fd))
            if MK is not None:
                Fd = Fd.join(MK.reindex(df.index, method="ffill"))
            f = Fd.iloc[-1].to_dict()
            L = LV.get(s_) or {}; c = float(df.Close.iloc[-1])
            if L.get("ath"):
                f["from_ath"] = c / L["ath"] - 1
            if L.get("atl"):
                f["from_atl"] = c / L["atl"] - 1
            f["age_years"] = len(LIFE[s_]) / 52.0
            f.update({k: lv[k] for k in BS.LEVEL_COLS})
            f["value_cr"] = float((df.Close * df.Volume).iloc[-20:].mean() / 1e7)
            keep.append((s_, lv, df)); feats.append(f)
        except Exception as e:
            print("Model C features failed", s_, e)
    if not keep:
        return None
    X = pd.DataFrame(feats)
    for f in meta["features"]:
        if f not in X:
            X[f] = np.nan
    X = X[meta["features"]].apply(pd.to_numeric, errors="coerce").astype("float32")
    prob = model.predict(X)
    prob10 = model10.predict(X) if model10 is not None else np.full(len(X), np.nan)
    con = np.asarray(model.predict(X, pred_contrib=True))[:, :len(meta["features"])]
    print(f"Model C: {len(keep)} stocks under a ceiling; mean chance {prob.mean():.3f}, top {np.sort(prob)[-10:].round(2)}")
    liquid = [i for i in np.argsort(-prob) if X.value_cr.iloc[i] >= 1.0]
    big = [i for i in liquid if X.value_cr.iloc[i] >= 20]       # large and mid caps trade far more than this
    order = liquid[:400] + [i for i in big if i not in set(liquid[:400])]
    order.sort(key=lambda i: -prob[i])
    syms = [keep[i][0] for i in order]
    Fu = fundamentals(syms, {k: v.get("yahoo") for k, v in info.items()},
                      prices={s_: float(data[s_].Close.iloc[-1]) for s_ in syms})
    rows, per = [], {g: 0 for g in CAP_SLOTS}
    for i in order:
        s_, lv, df = keep[i]
        ok, why = shariah(Fu.get(s_))
        if not ok:
            continue
        sh_ = (Fu.get(s_) or {}).get("shares")
        mc = float(df.Close.iloc[-1]) * float(sh_) / 1e7 if sh_ else np.nan
        if not np.isfinite(mc):
            continue
        cap = "Large cap" if mc >= CAP_LARGE else "Mid cap" if mc >= CAP_MID else "Small cap"
        if per[cap] >= 25:
            continue
        try:
            d = E.prepare(df.iloc[-400:]); off = len(df) - len(d); n = len(d)
            P, bl = lv["P"], lv["base_low"]
            pi = max(0, lv["pivot_t"] - off)
            bi = pi + int(np.argmin(d.Low.values[pi:]))
            eng = S[(S.symbol == s_) & ((S.R / P - 1).abs() < 0.015)] if len(S) else S
            pat = eng.pattern.iloc[0] if len(eng) else "Resistance ceiling"
            notes = (f"Ceiling at ₹{P:,.2f}, set {lv['level_age']} sessions ago and tested {lv['touches']} "
                     f"time{'s' if lv['touches'] != 1 else ''}; the base is {lv['base_depth'] * 100:.0f}% deep.")
            st = E._setup(pat, P, bl, P - bl, d, [[(pi, P), (n - 1, P)], [(bi, bl), (n - 1, bl)]], notes, pi)
            if st is None:
                continue
            if st["status"] == "Broken out":
                st["status"] = "Near breakout"
            idx = d.index
            st["lines"] = [[(str(idx[int(x)].date()), round(float(y), 2)) for x, y in seg] for seg in st["lines"]]
            st["start"] = str(idx[pi].date())
            last = d.iloc[-1]
            Lv = LV.get(s_) or {}
            fi = Fu.get(s_) or {}
            r = dict(st, symbol=s_, name=info.get(s_, {}).get("name", s_), exch=info.get(s_, {}).get("exch", "NSE"),
                     close=float(last.Close), price=float(last.Close), date=str(idx[-1].date()), tf="D",
                     value_cr=float(X.value_cr.iloc[i]), vol_ratio=float(last.Volume / last.vol50) if last.vol50 > 0 else None,
                     above200=bool(last.Close > last.sma200) if np.isfinite(last.sma200) else None, also=[],
                     rs=round(float(rs.get(s_, 50)), 0), zone=band_of(float(last.Close), Lv),
                     sector=fi.get("sector", ""), industry=fi.get("industry", ""), shariah=why, parts=None,
                     f_tests=float(lv["touches"]), f_base=float(lv["level_age"]), f_udr=None,
                     f_resist=round(P * (1 + lv["next_gap"]), 2) if np.isfinite(lv["next_gap"]) else None,
                     score=round(float(prob[i]) * 100, 1), cap=cap, mcap_cr=round(mc, 0),
                     prob10=round(float(prob10[i]) * 100, 1) if np.isfinite(prob10[i]) else None)
            ths = sorted(theme_of(s_, r["name"], r["industry"], T), key=lambda t: rank.get(t, 99))
            r["theme"] = ths[0] if ths else ""
            r["ptheme"] = priority_theme(s_, r["name"], r["industry"], T)
            r["scoreA"] = r["scoreC"] = r["score"]
            top = [j for j in np.argsort(-con[i])[:3] if con[i, j] > 0]
            r["c_reasons"] = [_c_text(meta["features"][j], X.iloc[i, j]) for j in top]
            r.update(chart_extras(pd.Series(r), df, df, float(rs.get(s_, 50))))
            rows.append(r); per[cap] += 1
        except Exception as e:
            print("Model C card failed", s_, e)
        if all(v >= 25 for v in per.values()):
            break
    print("Model C candidates by cap:", per)
    print("Model C top:", [(r["symbol"], r["score"]) for r in rows[:10]])
    return pd.DataFrame(rows)


E_PICKS = 20            # Model E: picks in one list, any company size
E_ZONE = 0.20           # up to 20% below the all-time high
E_MIN_AGE_DAYS = 91     # the all-time high must be at least ~3 months old to count as a ceiling
E_MULTI_YEARS = 2.0     # client (28 Dec 2026): all-time highs set 2+ years ago (multi-year records) are listed first


def model_e_setups(data, LV, LIFE, rs, info, S, T, rank):
    """Model E. Stocks 0-20% below their all-time (lifetime) high, set at least 3 months ago, plus those that
    closed 0.5%+ above such a high in the last 3 sessions. Score = ATH strength (closeness 25, age of the high 20,
    retests 15, base depth 10, pressure building 15, accumulation 10, trend 5). Ranked closest first in publish()."""
    import backtest2 as B2, bstudy as BS
    cands = []
    for s_, df in data.items():
        try:
            W = LIFE.get(s_)
            if W is None or len(W) < 20 or len(df) < 60:
                continue
            val = float((df.Close * df.Volume).iloc[-20:].mean() / 1e7)
            if not val >= 1.0:
                continue
            c = float(df.Close.iloc[-1]); asof_ = df.index[-1]
            L = LV.get(s_) or {}
            # the all-time high before the last 3 sessions, to recognise a fresh breakout
            dd = df.iloc[:-3]
            Wb = W[W.index < dd.index[-1] - pd.Timedelta(days=6)]
            hi_d, hi_w = float(dd.High.max()), (float(Wb.High.max()) if len(Wb) else 0.0)
            prev_ath = max(hi_d, hi_w)
            prev_date = dd.High.idxmax() if hi_d >= hi_w else Wb.High.idxmax()
            just = bool((df.Close.iloc[-3:] >= prev_ath * 1.005).any()) and c >= prev_ath
            if just:
                ath, ath_date = prev_ath, pd.Timestamp(prev_date)
            else:
                ath, ath_date = float(L.get("ath") or df.High.max()), pd.Timestamp(L.get("ath_date") or df.High.idxmax())
                if not c < ath:
                    continue
            age = (asof_ - ath_date).days
            dist = 1 - c / ath
            if age < E_MIN_AGE_DAYS or dist > E_ZONE:
                continue
            after = W[W.index > ath_date + pd.Timedelta(days=7)]
            if just:
                after = after[after.index < dd.index[-1]]
            hits = np.where(after.High.values >= ath * 0.95)[0]
            retests = int(1 + np.sum(np.diff(hits) > 2)) if len(hits) else 0
            base_low = float(after.Low.min()) if len(after) else float(df.Low.iloc[-20:].min())
            depth = 1 - base_low / ath
            q = E.prepare(df.iloc[-400:]).iloc[-1]
            up = df.Volume.iloc[-50:][df.Close.diff().iloc[-50:] > 0].sum()
            dn = df.Volume.iloc[-50:][df.Close.diff().iloc[-50:] < 0].sum()
            udr = float(up / dn) if dn > 0 else 2.0
            years = age / 365.25
            part = dict(close=25 * (1 - max(dist, 0) / E_ZONE), age=20 * min(years / 3, 1), retests=15 * min(retests / 3, 1),
                        base=10 * float(np.clip((0.6 - depth) / 0.25, 0, 1)), accum=10 * float(np.clip((udr - 0.8) / 0.7, 0, 1)),
                        trend=5.0 if (q.Close > q.sma50 > q.sma200) else 0.0)
            cands.append(dict(s=s_, df=df, W=W, c=c, ath=ath, ath_date=ath_date, age=age, dist=dist, just=just,
                              retests=retests, base_low=base_low, depth=depth, years=years, part=part, val=val))
        except Exception as e:
            print("Model E failed", s_, e)
    print("Model E candidates:", len(cands), "fresh breakouts:", sum(x["just"] for x in cands))
    if not cands:
        return None
    syms = [x["s"] for x in cands]
    Fu = fundamentals(syms, {k: v.get("yahoo") for k, v in info.items()}, prices={x["s"]: x["c"] for x in cands})
    meta, model, model10, MK = C2M.get("meta"), C2M.get("model"), C2M.get("model10"), C2M.get("MK")
    rows = []
    for x in cands:
        s_ = x["s"]
        ok, why = shariah(Fu.get(s_))
        if not ok:
            continue
        try:
            df, W, ath, c = x["df"], x["W"], x["ath"], x["c"]
            d = E.prepare(W.iloc[-400:]); n = len(d)
            ai = int(d.index.searchsorted(x["ath_date"] - pd.Timedelta(days=6)))
            ai = min(max(ai, 0), n - 2)
            seg = d.Low.values[ai + 1:] if ai + 1 < n else d.Low.values[-2:]
            bi = ai + 1 + int(np.argmin(seg)) if ai + 1 < n else n - 2
            bl = min(x["base_low"], ath * 0.97)
            notes = (f"All-time high ₹{ath:,.2f} set {x['ath_date'].date()} ({x['years']:.1f} years ago); "
                     f"{x['retests']} retest{'s' if x['retests'] != 1 else ''} since; deepest fall {x['depth'] * 100:.0f}%.")
            st = E._setup("All-time high", ath, bl, ath - bl, d, [[(ai, ath), (n - 1, ath)], [(bi, bl), (n - 1, bl)]], notes, ai)
            if st is None:
                continue
            st["status"] = "Broke out (all-time high)" if x["just"] else "Near breakout"
            idx = d.index
            st["lines"] = [[(str(idx[int(a_)].date()), round(float(b_), 2)) for a_, b_ in seg_] for seg_ in st["lines"]]
            st["start"] = str(idx[ai].date())
            last = E.prepare(df.iloc[-400:]).iloc[-1]
            Lv = LV.get(s_) or {}; fi = Fu.get(s_) or {}
            sh_ = fi.get("shares")
            mc = c * float(sh_) / 1e7 if sh_ else np.nan
            cap = ("Large cap" if mc >= CAP_LARGE else "Mid cap" if mc >= CAP_MID else "Small cap") if np.isfinite(mc) else ""
            r = dict(st, symbol=s_, name=info.get(s_, {}).get("name", s_), exch=info.get(s_, {}).get("exch", "NSE"),
                     close=c, price=c, date=str(df.index[-1].date()), tf="W", value_cr=x["val"],
                     vol_ratio=float(last.Volume / last.vol50) if last.vol50 > 0 else None,
                     above200=bool(last.Close > last.sma200) if np.isfinite(last.sma200) else None, also=[],
                     rs=round(float(rs.get(s_, 50)), 0), zone=band_of(c, Lv), sector=fi.get("sector", ""),
                     industry=fi.get("industry", ""), shariah=why, parts=None, f_tests=float(x["retests"]),
                     f_base=float(round(x["age"] / 7)), f_udr=None, f_resist=None, cap=cap,
                     mcap_cr=round(mc, 0) if np.isfinite(mc) else None, e_dist=round(x["dist"] * 100, 2),
                     ath=round(ath, 2), ath_date=str(x["ath_date"].date()), ath_years=round(x["years"], 1),
                     retests=x["retests"], base_depth_pct=round(x["depth"] * 100, 1), just_broke=x["just"],
                     prob5=np.nan, prob10=np.nan, c_reasons=[])
            ths = sorted(theme_of(s_, r["name"], r["industry"], T), key=lambda t: rank.get(t, 99))
            r["theme"] = ths[0] if ths else ""
            r["ptheme"] = priority_theme(s_, r["name"], r["industry"], T)
            r.update(chart_extras(pd.Series(r), W, df, float(rs.get(s_, 50))))
            r["score"] = round(sum(x["part"].values()) + 15 * float(r.get("pressure") or 0), 1)
            r["scoreA"] = r["scoreC"] = r["scoreE"] = r["score"]
            if model is not None and not x["just"] and x["dist"] <= 0.10:     # learned chance (study covers up to 10% below)
                try:
                    Fd = B2.features(df); Fd = Fd.join(BS.change_features(Fd))
                    if MK is not None:
                        Fd = Fd.join(MK.reindex(df.index, method="ffill"))
                    f = Fd.iloc[-1].to_dict()
                    if Lv.get("ath"):
                        f["from_ath"] = c / Lv["ath"] - 1
                    if Lv.get("atl"):
                        f["from_atl"] = c / Lv["atl"] - 1
                    f["age_years"] = len(W) / 52.0
                    h_, l_, c_ = df.High.values, df.Low.values, df.Close.values
                    near = np.where(h_ >= ath * 0.985)[0]
                    lo10 = float(l_[-10:].min())
                    f.update(dist=ath / c - 1, level_age=min(int(np.busday_count(x["ath_date"].date(), df.index[-1].date())), 750),
                             touches=x["retests"] + 1, base_depth=x["depth"], lows_rise=lo10 / x["base_low"] - 1,
                             last_touch_bars=int(len(c_) - 1 - near[-1]) if len(near) else 750,
                             closes_near20=int((c_[-20:] >= ath * 0.98).sum()),
                             level_is_hi252=float(ath >= h_[-252:].max() * 0.995), next_gap=np.nan,
                             close_vs_5=float(c_[-1] / c_[-6] - 1), value_cr=x["val"])
                    X = pd.DataFrame([f])
                    for k in meta["features"]:
                        if k not in X:
                            X[k] = np.nan
                    X = X[meta["features"]].apply(pd.to_numeric, errors="coerce").astype("float32")
                    r["prob5"] = round(float(model.predict(X)[0]) * 100, 1)
                    if model10 is not None:
                        r["prob10"] = round(float(model10.predict(X)[0]) * 100, 1)
                except Exception as e:
                    print("Model E chance failed", s_, e)
            rows.append(r)
        except Exception as e:
            print("Model E card failed", s_, e)
    print("Model E rows:", len(rows))
    return pd.DataFrame(rows) if rows else None


def model_c_scores(S, data, LV, LIFE):
    """Score every setup with the trained Model C (downloaded from the 'modelc' branch).
    Also returns, for each setup, the three measurements that raised its score the most."""
    none = (pd.Series(np.nan, index=S.index), pd.Series([[] for _ in range(len(S))], index=S.index))
    try:
        import requests, lightgbm as lgb
        import backtest2 as B2
        meta = requests.get(MC_URL + "meta.json", timeout=60).json()
        txt = requests.get(MC_URL + "modelC.txt", timeout=120).text
        model = lgb.Booster(model_str=txt)
    except Exception as e:
        print("Model C not available yet:", e)
        return none
    MK = B2.market()
    rows = []
    cache = {}
    for i, r in S.iterrows():
        sym = r.symbol
        if sym not in cache:
            df = data[sym]
            F = B2.features(df).iloc[-1].copy()
            lv = LV.get(sym) or {}
            c = float(df.Close.iloc[-1])
            if lv.get("ath"):
                F["from_ath"] = c / lv["ath"] - 1
            if lv.get("atl"):
                F["from_atl"] = c / lv["atl"] - 1
            F["age_years"] = len(LIFE[sym]) / 52.0
            if MK is not None and len(MK):
                F = pd.concat([F, MK.iloc[-1]])
            cache[sym] = F
        p = r.parts if isinstance(r.parts, dict) else {}
        rec = dict(cache[sym])
        rec.update({f"p_{k}": p.get(k) for k in ("pattern", "tests", "base", "volume", "tightness", "room", "closeness", "rr")})
        rec.update(f_tests=r.get("f_tests"), f_base=r.get("f_base"), f_udr=r.get("f_udr"), rr=r.rr, dist=r.dist,
                   risk_pct=r.risk_pct, target_pct=r.target / r.entry - 1, value_cr=r.value_cr, price=r.price,
                   tf=r.tf, pattern=r.pattern)
        rows.append(rec)
    X = pd.DataFrame(rows, index=S.index)
    for f in meta["features"]:
        if f not in X:
            X[f] = np.nan
    X = X[meta["features"]]
    for c_, levels_ in meta["categories"].items():
        X[c_] = pd.Categorical(X[c_], categories=levels_)
    for f in meta["features"]:
        if f not in meta["categories"]:
            X[f] = pd.to_numeric(X[f], errors="coerce")
    pred = model.predict(X)
    q = np.array(meta["quantiles"])
    reasons = [[] for _ in range(len(X))]
    try:
        con = np.asarray(model.predict(X, pred_contrib=True))[:, :len(meta["features"])]
        for i in range(len(X)):
            top = [j for j in np.argsort(-con[i])[:3] if con[i, j] > 0]
            reasons[i] = [_c_text(meta["features"][j], X.iloc[i, j]) for j in top]
    except Exception as e:
        print("Model C reasons unavailable:", e)
    return (pd.Series(np.round(np.interp(pred, q, np.linspace(0, 100, len(q))), 1), index=S.index),
            pd.Series(reasons, index=S.index))


def build_common(out_dir):
    """Fifth page: the stocks that appear in the top-10 lists of all four pages (current app, A, B, C).
    When no stock is in all four, the ones in 3 of 4 and then 2 of 4 are shown, clearly labelled."""
    LISTS = [("Current app", ""), ("Model A", "model-a"), ("Model B", "model-b"), ("Model C", "model-c"), ("Model E", "model-e")]
    got = {}
    for name, folder in LISTS:
        try:
            got[name] = json.load(open(os.path.join(out_dir, folder, "latest.json")))
        except Exception as e:
            print("agreement page: cannot read", name, e)
    if not got:
        return
    asof = max(d.get("asof", "") for d in got.values())
    used = [n for n, _ in LISTS if n in got and got[n].get("asof") == asof]   # only lists from the same closing day
    stale = [n for n, _ in LISTS if n not in used]
    rank, card = {}, {}
    for n in used:
        ps = (got[n]["picks"] if got[n].get("keep_order") else          # the order shown on that page
              sorted(got[n]["picks"], key=lambda p: -float(p.get("pkey") or p.get("score") or 0)))
        ps = [p for p in ps if not p.get("just_broke")]       # Model E's fresh breakouts are information only
        for i, p in enumerate(ps, 1):
            rank.setdefault(p["symbol"], {})[n] = i
            card.setdefault(p["symbol"], {})[n] = p
    rows = [(s, r) for s, r in rank.items() if len(r) >= 2]
    rows.sort(key=lambda x: (-len(x[1]), sum(x[1].values()) / len(x[1])))
    picks = []
    for s, r in rows[:TOP_N]:
        src = next(card[s][n] for n in ("Model C", "Model A", "Model B", "Current app") if n in card[s])
        p = dict(src)
        p["agree_n"], p["agree_of"] = len(r), len(LISTS)
        p["agree"] = {n: r[n] for n, _ in LISTS if n in r}
        p["streak"], p["confidence"] = None, None
        line = f"Picked by {len(r)} of {len(LISTS)}: " + " · ".join(f"{n} #{k}" for n, k in p["agree"].items())
        p["reasons"] = [line] + [x for x in (src.get("reasons") or [])][:4]
        p["c_reasons"] = (card[s].get("Model C") or {}).get("c_reasons") or []
        picks.append(p)
    n4 = sum(p["agree_n"] == len(LISTS) for p in picks)
    base = got.get("Model A") or next(iter(got.values()))
    res = dict(asof=asof, generated=dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
               universe=base.get("universe"), universe_nse=base.get("universe_nse"), universe_bse=base.get("universe_bse"),
               scanned=base.get("scanned"), setups=base.get("setups"), regime=base.get("regime", {}), themes=base.get("themes", []),
               shariah=base.get("shariah"), picks=picks, watchlist=[], model="ALL", model_name=MODEL_NAMES["ALL"],
               keep_order=True, lists_used=used, lists_missing=stale,
               heading=((f"{n4} stock{'s' if n4 != 1 else ''} in all {len(LISTS)} lists" if n4 else f"No stock is in all {len(LISTS)} lists today")
                        + ((f" — then {len(picks) - n4} picked by 2 or more of the {len(LISTS)}" if n4 else
                            f" — showing the {len(picks)} picked by 2 or more of the {len(LISTS)}") if len(picks) > n4 else "")))
    OUT = os.path.join(out_dir, "model-common")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "latest.json"), "w"), separators=(",", ":"))
    write_page(OUT, "ALL")
    print("agreement page:", [(p["symbol"], p["agree_n"]) for p in picks], "lists", used, "missing", stale)


def write_page(OUT, MODEL):
    """Each model's folder gets a copy of the app page with the model named at the top."""
    try:
        h = open(os.path.join(HERE, "model_page.html"), encoding="utf-8").read()
        banner = (f'<div style="background:#1b2a41;color:#fff;padding:8px 14px;font:600 13px/1.4 system-ui,sans-serif">'
                  f'{MODEL_NAMES[MODEL]} · <a style="color:#f3c969" href="../model-a/">A</a> · '
                  f'<a style="color:#f3c969" href="../model-b/">B</a> · <a style="color:#f3c969" href="../model-c/">C</a> · '
                  f'<a style="color:#f3c969" href="../model-e/">E</a> · '
                  f'<a style="color:#f3c969" href="../">current app</a> · <a style="color:#f3c969" href="../model-common/">all agree</a></div>')
        h = h.replace("<body>", "<body>" + banner, 1)
        h = re.sub(r"<title>.*?</title>", ("<title>All models agree · Breakout picks</title>" if MODEL == "ALL" else
                   f"<title>Model {MODEL} · Breakout picks</title>"), h, count=1, flags=re.S)
        open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(h)
    except Exception as e:
        print("page copy failed:", e)


def publish(MODEL, S, a, uni, data, LV, LIFE, MON, asof, regime, TS, info):
    col = "score" + MODEL
    if S[col].isna().all():
        print("model", MODEL, "has no scores - page left unchanged"); return
    OUT = os.path.join(a.out, "model-" + MODEL.lower())
    os.makedirs(os.path.join(OUT, "picks"), exist_ok=True)
    latest_path = os.path.join(OUT, "latest.json")
    S = S[S[col].notna()].copy()
    S["score"] = S[col].round(1)
    LIVE = ["Near breakout", "Breakout today", "Breakout this week", "Breakout this month"]
    if "ptheme" not in S:
        S["ptheme"] = ""
    S["pkey"] = S.score + S.ptheme.fillna("").map(prio_bonus)       # client's priority themes win close calls
    order = ["pkey", "score", "scoreA"] if col != "scoreA" else ["pkey", "score"]
    if MODEL == "E":                                     # all-time high: smallest gap first; near-ties (0.2 pts) by ATH
        S = S[S.value_cr >= 1.0].copy()                  # strength; priority themes move ahead of stocks up to 1 pt closer
        adj = S.e_dist - S.ptheme.fillna("").map(lambda t: 1.0 if t in PRIORITY_THEMES else 0.0)
        S["pkey"] = -np.floor(adj / 0.2) * 1000 + S.score
        S["pkey"] += np.where(S.ath_years.astype(float) >= E_MULTI_YEARS, 1e7, 0.0)   # multi-year highs first
        order = ["pkey"]
    elif MODEL == "C":                                   # the learned model judges the ceiling itself; stocks must trade
        S = S[S.status.isin(LIVE) & (S.value_cr >= 1.0)]
    else:
        tests_ok = (S.f_tests.fillna(0) >= 2) | S.pattern.isin(HIGH_PATTERNS)   # a real ceiling: tested at least twice
        S = S[S.status.isin(LIVE) & tests_ok]
    elig = S.sort_values(order, ascending=False).drop_duplicates("symbol")
    if MODEL == "E":                                     # fresh breakouts after the stocks still below their high
        elig = pd.concat([elig[~elig.just_broke], elig[elig.just_broke]])
    HOLD = {"M": 250, "W": 90, "D": 30}
    TNAME = {"M": "Long-term (monthly)", "W": "Medium-term (weekly)", "D": "Short-term (daily)"}
    if MODEL == "C" and "cap" in elig:                   # 6 large, 6 mid, 8 small caps, each ranked by the 5-session chance
        picks = pd.concat([elig[elig.cap == g].head(n) for g, n in CAP_SLOTS.items()]).copy()
    elif MODEL == "E":                                   # 20 closest to their all-time high, then up to 5 fresh breakouts
        main_ = elig[~elig.just_broke].head(E_PICKS).copy()
        main_["section"] = np.where(main_.ath_years.astype(float) >= E_MULTI_YEARS,
                                    "Multi-year high (set 2+ years ago)", "Closest to their all-time high (newer highs)")
        brk_ = elig[elig.just_broke].sort_values("e_dist").head(5).assign(section="Just broke out (for information)")
        picks = pd.concat([main_, brk_]).copy()
    else:
        picks = elig.head(min(a.top, TOP_N)).copy()      # this model's top 10: strongest breakout first
    picks["group"] = picks.tf.map(TNAME)
    MKT = {s_: k + 1 for k, s_ in enumerate(elig.symbol)}
    print("model", MODEL, "picks by timeframe:", picks.tf.value_counts().to_dict())
    rest = elig[~elig.symbol.isin(picks.symbol)]
    watch = rest.head(40)
    BT = load_backtest(a.out)
    hist_path = os.path.join(OUT, "history.json")
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    days = sorted({h_["date"] for h_ in hist if h_["date"] < str(asof.date())}, reverse=True)
    onday = {}
    for h_ in hist:
        onday.setdefault(h_["date"], set()).add(h_["symbol"])
    STREAK = {}
    for s_ in picks.symbol:
        k_ = 0
        for d_ in days:
            if s_ in onday.get(d_, ()):
                k_ += 1
            else:
                break
        STREAK[s_] = k_

    def reasons_for(r, p):
        """Plain-language reasons this setup ranks where it does."""
        out_ = []
        u = {"D": "day", "W": "week", "M": "month"}[r["tf"]]
        if MODEL == "E":
            ath, ad = float(r["ath"]), str(r.get("ath_date"))
            if r.get("just_broke"):
                out_.append(f"Closed above its all-time high of ₹{ath:,.2f} (set {ad}, {float(r['ath_years']):.1f} years earlier) "
                            f"in the last 3 sessions — now {-float(r['e_dist']):.1f}% above it")
            else:
                out_.append(f"{float(r['e_dist']):.1f}% below its all-time high of ₹{ath:,.2f} (set {ad}, "
                            f"{float(r['ath_years']):.1f} years ago) — breakout = a close at ₹{ath * 1.005:,.2f} or more")
            rt = int(r.get("retests") or 0)
            out_.append(f"Came back within 5% of the all-time high {rt} time{'s' if rt != 1 else ''} since it was set; "
                        f"deepest fall from it {float(r['base_depth_pct']):.0f}%")
            if pd.notna(r.get("prob5")):
                out_.append(f"Learned chance of a close above the all-time high: {int(float(r['prob5']) + 0.5)}% within 5 sessions, "
                            f"{int(float(r['prob10']) + 0.5)}% within 10 (estimate, from the breakout study)")
            out_ += list(r.get("signs") or [])[:2]
            if r.get("leader"):
                out_.append(f"Market leader: stronger than {float(r['rs']):.0f}% of stocks over 6 months")
            return out_[:6]
        if MODEL == "C" and pd.notna(r.get("score")):
            p10 = r.get("prob10")
            out_.append(f"{int(float(r['score']) + 0.5)}% chance of a close above ₹{float(r['R']) * 1.005:,.2f} (0.5% over the ₹{float(r['R']):,.2f} ceiling) "
                        f"within 5 sessions" + (f" · {int(float(p10) + 0.5)}% within 10 sessions (for information)" if pd.notna(p10) else ""))
            out_.append(f"{(1 - float(r['close']) / float(r['R'])) * 100:.1f}% below the ceiling — potential gain from today's close "
                        f"to the ceiling +{float(r['dist']) * 100:.1f}%")
        if r["pattern"] in HIGH_PATTERNS:
            out_.append(f"Pushing into a major high at ₹{float(r['R']):,.2f} — no old sellers above it")
        elif r.get("f_tests"):
            out_.append(f"{int(r['f_tests'])} tests of the ₹{float(r['R']):,.2f} ceiling ({r['pattern']})")
        dist = float(r["dist"])
        if MODEL == "C":
            pass
        elif dist > 0:
            out_.append(f"{dist * 100:.1f}% below the breakout level" + (" — inside the buy zone" if r.get("in_zone") else ""))
        else:
            out_.append(f"Closed {-dist * 100:.1f}% above the breakout level this {u}")
        out_ += list(r.get("signs") or [])[:3]
        if r.get("leader"):
            out_.append(f"Market leader: stronger than {float(r['rs']):.0f}% of stocks over 6 months, in an uptrend near its high")
        return out_[:6]

    def chart_data(sym, tfk="D"):
        src, n = {"D": (data[sym], 180), "W": (LIFE[sym], 104), "M": (MON[sym], 120)}[tfk]
        df = E.prepare(src.iloc[-400:]).iloc[-n:]
        return dict(t=[str(i.date()) for i in df.index], o=df.Open.round(2).tolist(), h=df.High.round(2).tolist(),
                    l=df.Low.round(2).tolist(), c=df.Close.round(2).tolist(), v=df.Volume.astype(int).tolist(),
                    sma50=[None if pd.isna(x) else round(x, 2) for x in df.sma50])

    def life_data(sym):
        w = LIFE[sym]
        return dict(t=[str(i.date()) for i in w.index], o=[sig(x) for x in w.Open], h=[sig(x) for x in w.High],
                    l=[sig(x) for x in w.Low], c=[sig(x) for x in w.Close])

    def pack(r, chart=True):
        p = {k: r[k] for k in ["symbol", "name", "exch", "pattern", "status", "close", "R", "entry", "stop", "target", "rr",
                               "risk_pct", "dist", "score", "notes", "rs", "value_cr", "vol_ratio", "above200", "also",
                               "lines", "start", "tf", "zone", "sector", "industry", "shariah", "theme"]}
        p["group"] = r.get("group", "")
        p["hold"] = HOLD[r["tf"]]
        p["mkt_rank"] = MKT.get(r["symbol"])
        p["low_liq"] = bool(r["value_cr"] < 5 or r["price"] < 20)
        p["parts"] = r.get("parts") if isinstance(r.get("parts"), dict) else None
        p["ptheme"] = PRIORITY_THEMES[r["ptheme"]][2] if r.get("ptheme") in PRIORITY_THEMES else ""
        p["pkey"] = round(float(r["pkey"]), 2) if pd.notna(r.get("pkey")) else None
        for k in ["pressure", "base_low", "bz_lo"]:
            v = r.get(k)
            p[k] = None if v is None or not np.isfinite(float(v)) else round(float(v), 3)
        p["in_zone"], p["leader"] = bool(r.get("in_zone")), bool(r.get("leader"))
        p["signs"] = list(r.get("signs") or [])
        p["streak"] = STREAK.get(r["symbol"], 0)          # 0 = new today, else consecutive earlier days on this page
        p["reasons"] = reasons_for(r, p)
        if MODEL == "C":
            p["c_reasons"] = list(r.get("c_reasons") or [])
            sc = float(r["score"])
            p["prob"] = round(sc, 1)
            p["prob10"] = r.get("prob10") if pd.notna(r.get("prob10")) else None
            p["cap"] = r.get("cap")
            p["mcap_cr"] = r.get("mcap_cr")
            p["confidence"] = "High" if sc >= C_CONF["High"] else "Medium" if sc >= C_CONF["Medium"] else "Low"
        if MODEL == "E":
            for k in ("e_dist", "ath", "ath_date", "ath_years", "retests", "base_depth_pct", "prob5", "prob10", "cap",
                      "mcap_cr", "section", "just_broke"):
                v = r.get(k)
                v = None if v is None or (isinstance(v, float) and not np.isfinite(v)) else (bool(v) if k == "just_broke" else v)
                p["e_" + k if k in ("ath", "ath_date") else k] = v      # the lifetime ath/ath_date fields stay for the chart
        for k in ["f_tests", "f_base", "f_udr", "f_resist"]:
            v = r.get(k)
            p[k] = None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)
        for k in ["close", "R", "entry", "stop", "target"]:
            p[k] = round(float(p[k]), 2)
        for k in ["rr", "risk_pct", "dist", "value_cr", "vol_ratio"]:
            p[k] = None if p[k] is None or pd.isna(p[k]) else round(float(p[k]), 3)
        p["also"] = p["also"] if isinstance(p["also"], list) else []
        for k, v in list(p.items()):                       # no NaN in the JSON
            if isinstance(v, float) and not np.isfinite(v):
                p[k] = None
        if r["symbol"] in LV:
            p.update(LV[r["symbol"]])
        if chart:
            p["chart"] = chart_data(r["symbol"], r["tf"])
            p["life"] = life_data(r["symbol"])
            p["bt"] = bt_for(BT, float(r["score"]), r["pattern"], r["zone"]) if r["tf"] == "D" else None
        else:
            p.pop("lines", None)
        return p

    out = dict(asof=str(asof.date()), generated=dt.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
               universe=len(uni), universe_nse=int((uni.exch == "NSE").sum()), universe_bse=int((uni.exch == "BSE").sum()),
               scanned=len(data), setups=len(S), regime=regime,
               picks=[pack(r) for _, r in picks.iterrows()],
               watchlist=[pack(r, chart=False) for _, r in watch.iterrows()])
    out["themes"] = TS
    out["model"] = MODEL
    out["model_name"] = MODEL_NAMES[MODEL]
    out["eligible_n"] = len(MKT)
    out["keep_order"] = True                             # picks are already in order (score, priority themes in close calls)
    if MODEL == "E":
        nb = int(picks.just_broke.sum()) if "just_broke" in picks else 0
        nm = int((picks.section == "Multi-year high (set 2+ years ago)").sum())
        out["heading"] = (f"{len(picks) - nb} stocks closest to their all-time high ({nm} multi-year highs first)"
                          + (f" + {nb} that just broke above it" if nb else ""))
    if MODEL == "C":
        cnt_ = picks.cap.value_counts().to_dict() if "cap" in picks else {}
        out["heading"] = (f"{len(picks)} picks: " + ", ".join(f"{cnt_.get(g, 0)} {g.lower()}" for g in CAP_SLOTS)
                          + " — each group ranked by the 5-session chance")
    out["shariah"] = "All picks pass the screen: no banks, NBFCs or other finance, alcohol, tobacco, gambling or entertainment companies; debt and cash each no more than 50% of market value."
    if BT:
        out["backtest"] = {k: v for k, v in BT.items() if k in ("generated", "stocks", "years", "signals", "triggered",
                                                                 "hit_rate", "avg_r", "by_score", "by_group", "by_pattern")}

    hist = update_history(hist, data)
    have = {(p["date"], p["symbol"]) for p in hist}
    for p in out["picks"]:
        if (out["asof"], p["symbol"]) not in have:
            hist.append(dict(date=out["asof"], symbol=p["symbol"], name=p["name"], pattern=p["pattern"], group=p["group"],
                             tf=p["tf"], hold=p["hold"],
                             entry=p["entry"], stop=p["stop"], target=p["target"], score=p["score"], result="waiting"))
    out["track_record"] = stats(hist)
    json.dump(hist, open(hist_path, "w"), indent=0)
    json.dump(out, open(latest_path, "w"), separators=(",", ":"))
    arch = {k: v for k, v in out.items() if k not in ("watchlist", "picks", "backtest")}
    arch["picks"] = [{k: v for k, v in p.items() if k not in ("chart", "life")} for p in out["picks"]]
    json.dump(arch, open(os.path.join(OUT, "picks", out["asof"] + ".json"), "w"), separators=(",", ":"))
    print("model", MODEL, "picks:", [p["symbol"] for p in out["picks"]])
    write_page(OUT, MODEL)




if __name__ == "__main__":
    main()
