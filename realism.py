import os, pickle, warnings
import numpy as np, pandas as pd, yfinance as yf
warnings.filterwarnings("ignore")

BT_START, BT_END, DATA_START = "2024-11-01", "2026-10-31", "2023-08-01"
TD, INITIAL_CAP, N_HOLD, TC_BPS = 252, 1_000_000, 20, 10
OUT = "output/momentum/"
RENAME = {"BK": "BNY"}

def load_list(fn):
    df = pd.read_csv(fn); df["Symbol"] = df["Symbol"].str.replace(".", "-", regex=False).replace(RENAME)
    return df["Symbol"].tolist(), df.set_index("Symbol")["Sector"]

U_now, _ = load_list("sp100_constituents.csv")
U_pit, sec_pit = load_list("sp100_constituents_2024-10.csv")
ALL = sorted(set(U_now) | set(U_pit) | {"SPY"})

CACHE = "output/data_cache_oc.pkl"
if os.path.exists(CACHE):
    px = pickle.load(open(CACHE, "rb"))
else:
    px = yf.download(ALL, start=DATA_START, end=pd.Timestamp(BT_END) + pd.Timedelta(days=1), auto_adjust=True, progress=False)[["Open", "Close"]]
    pickle.dump(px, open(CACHE, "wb"))
rf_raw = yf.download("^IRX", start=DATA_START, end=pd.Timestamp(BT_END) + pd.Timedelta(days=1), auto_adjust=False, progress=False)["Close"]
if isinstance(rf_raw, pd.DataFrame): rf_raw = rf_raw.iloc[:, 0]

close, opn = px["Close"].ffill(), px["Open"].ffill()
idx = close.index
rf = (rf_raw.reindex(idx).ffill() / 100 / TD).fillna(0.0)
month_ends = idx[idx.to_series().groupby([idx.year, idx.month]).transform("max") == idx]

def universe(names):
    ok = [t for t in names if t in close.columns and close[t].loc[:BT_START].isna().mean() < 0.05]
    return ok, sorted(set(names) - set(ok))

def simulate(stocks, exec_at="close"):
    C = close[stocks]; O = opn[stocks]
    r_cc = C.pct_change()
    r_co = O / C.shift(1) - 1
    r_oc = C / O - 1
    form = month_ends[month_ends < BT_START][-1:].append(month_ends[(month_ends >= BT_START) & (month_ends < BT_END)])
    days = idx[(idx > form[0]) & (idx <= BT_END)]
    def target(d):
        p = C.loc[:d]; sig = (p.iloc[-22] / p.iloc[-253] - 1).dropna()
        top = sig.sort_values(ascending=False).index[:N_HOLD]
        w = pd.Series(0.0, index=stocks); w[top] = 1 / N_HOLD; return w
    w = pd.Series(0.0, index=stocks); V = INITIAL_CAP
    pending = target(form[0])
    out = pd.Series(index=days, dtype=float); contrib = {}
    if exec_at == "close":
        cost = (pending - w).abs().sum() * TC_BPS / 1e4 * V; V -= cost; w = pending; pending = None
    for d in days:
        V0 = V
        if pending is not None:
            r1 = r_co.loc[d].fillna(0.0); g1 = (w * (1 + r1)).sum() if w.sum() > 0 else 1.0
            V *= g1; w = w * (1 + r1) / g1 if w.sum() > 0 else w
            cost = (pending - w).abs().sum() * TC_BPS / 1e4 * V; V -= cost; w = pending; pending = None
            r2 = r_oc.loc[d].fillna(0.0); g2 = (w * (1 + r2)).sum(); V *= g2; w = w * (1 + r2) / g2
        else:
            r = r_cc.loc[d].fillna(0.0); g = (w * (1 + r)).sum(); V *= g; w = w * (1 + r) / g
        if d in set(form[1:]):
            nw = target(d)
            if exec_at == "close":
                cost = (nw - w).abs().sum() * TC_BPS / 1e4 * V; V -= cost; w = nw
            else:
                pending = nw
        out[d] = V / V0 - 1
    return out

def metrics(r, bm):
    ex, exb = r - rf.reindex(r.index), bm - rf.reindex(r.index)
    beta = np.cov(ex, exb)[0, 1] / exb.var(); cum = (1 + r).cumprod()
    return pd.Series({"total_return": (1 + r).prod() - 1, "ann_return": (1 + r).prod() ** (TD / len(r)) - 1, "ann_vol": r.std() * np.sqrt(TD),
                      "sharpe": ex.mean() / r.std() * np.sqrt(TD), "beta": beta, "alpha_ann": (ex.mean() - beta * exb.mean()) * TD,
                      "treynor": ex.mean() * TD / beta, "max_dd": (cum / cum.cummax() - 1).min()})

rows, series = {}, {}
for uname, ulist in [("Today's S&P 100 (biased)", U_now), ("S&P 100 as of Oct 2024 (point-in-time)", U_pit)]:
    stocks, dropped = universe(ulist)
    print(uname, len(stocks), "names; dropped:", dropped)
    for ex in ("close", "next-open"):
        r = simulate(stocks, ex); spy = close["SPY"].pct_change().reindex(r.index)
        key = f"{uname} | {ex} execution"; rows[key] = metrics(r, spy); series[key] = r
spy = close["SPY"].pct_change().reindex(series[list(series)[0]].index)
rows["SPY"] = metrics(spy, spy)
R = pd.DataFrame(rows).T
pd.set_option("display.width", 220, "display.float_format", "{:,.4f}".format)
print("\n", R.to_string())

stocks_pit, _ = universe(U_pit)
print("\nIn PIT universe but not today's:", sorted(set(stocks_pit) - set(U_now)))
print("In today's but not PIT:", sorted(set(universe(U_now)[0]) - set(U_pit)))

with pd.ExcelWriter(OUT + "realism.xlsx") as xw:
    R.to_excel(xw, "Realism_grid")
    pd.DataFrame(series).assign(SPY=spy).to_excel(xw, "Daily")
    pd.DataFrame({"Oct2024_only": pd.Series(sorted(set(U_pit) - set(U_now))), "Today_only": pd.Series(sorted(set(U_now) - set(U_pit)))}).to_excel(xw, "Universe_diff", index=False)
print("written", OUT + "realism.xlsx")
